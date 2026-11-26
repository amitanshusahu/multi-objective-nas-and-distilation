#!/usr/bin/env python3
"""Evaluate the pretrained CIFAR-10 ResNet-18 teacher and cache its logits.

This is the first real experiment in the project:
  1. load the pretrained teacher (timm; no `detectors` dependency),
  2. verify its accuracy on the official CIFAR-10 test set,
  3. cache test logits (and optionally the 50k train logits) for KD training.

The model card reports 94.98% test accuracy:
https://huggingface.co/edadaltocg/resnet18_cifar10

GPU optional (CPU is fine for evaluation):
    pip install timm scikit-learn
    python teacher_eval.py --data-dir ./data --output-dir ./artifacts/teacher \
        --cache-train-logits

Outputs:
    artifacts/teacher/teacher_test_metrics.json
    artifacts/teacher/teacher_test_logits.pt
    artifacts/teacher/teacher_train_logits.pt   (if --cache-train-logits)
    artifacts/teacher/confusion_matrix.csv

Important:
    The teacher was pretrained on the 50k CIFAR-10 *train* set. Its accuracy on
    any split of that set is in-sample. Use the official 10k test set for the
    teacher's generalization estimate. The student's validation split is still
    clean because the student never trains on it.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
# This checkpoint's config.json uses a non-standard CIFAR-10 std. Using the
# common CIFAR-10 std (0.2470, 0.2435, 0.2616) will lower the accuracy.
CIFAR10_STD = (0.2023, 0.1994, 0.201)
MODEL_CARD_ACCURACY = 0.9498
CHECKPOINT_URL = (
    "https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/main/pytorch_model.bin"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/teacher"))
    parser.add_argument("--model-name", default="resnet18_cifar10")
    parser.add_argument("--checkpoint-url", default=CHECKPOINT_URL)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--test-limit", type=int, default=0, help="0 = full 10k test set")
    parser.add_argument(
        "--cache-train-logits",
        action="store_true",
        help="Also cache logits for the 50k CIFAR-10 train set (useful for KD).",
    )
    return parser.parse_args()


def build_teacher(checkpoint_url: str):
    """Build the CIFAR-adapted ResNet-18 and load the pretrained checkpoint.

    Replicates detectors' `_create_resnet_small` without depending on the
    outdated `detectors` package, which is incompatible with timm 1.x.
    """
    import timm
    from torch import nn

    model = timm.create_model("resnet18", pretrained=False)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)

    state_dict = torch.hub.load_state_dict_from_url(
        checkpoint_url,
        map_location="cpu",
        file_name="resnet18_cifar10.pth",
    )
    model.load_state_dict(state_dict)
    model.eval()
    model.requires_grad_(False)

    if int(model.fc.out_features) != 10:
        raise SystemExit("Expected 10 CIFAR classes.")

    return model, CIFAR10_MEAN, CIFAR10_STD, (3, 32, 32)


def make_loader(dataset, batch_size: int, workers: int, shuffle: bool = False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    start = time.perf_counter()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels.cpu())
    elapsed = time.perf_counter() - start
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), elapsed


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    preds = logits.argmax(dim=1).numpy()
    labels_np = labels.numpy()
    accuracy = float((preds == labels_np).mean())

    precision, recall, f1, support = precision_recall_fscore_support(
        labels_np, preds, labels=list(range(10)), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels_np, preds, labels=list(range(10)), average="macro", zero_division=0
    )
    cm = confusion_matrix(labels_np, preds, labels=list(range(10)))

    per_class = {}
    for index, name in enumerate(CIFAR10_CLASSES):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }

    return {
        "accuracy": accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix_true_rows_predicted_columns": cm.tolist(),
    }


def write_confusion_csv(path: Path, matrix: list[list[int]]) -> None:
    lines = ["true\\predicted," + ",".join(CIFAR10_CLASSES)]
    for name, row in zip(CIFAR10_CLASSES, matrix):
        lines.append(name + "," + ",".join(str(value) for value in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, mean, std, input_size = build_teacher(args.checkpoint_url)
    model.to(device)

    if input_size[-1] != 32:
        print(f"WARNING: model expects input size {input_size}, not 32x32. Check preprocessing.")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    print(f"Device: {device}")
    print(f"Model: {args.model_name}")
    print(f"Normalization: mean={mean}, std={std}")
    print(f"Input size: {input_size}")

    test_set = datasets.CIFAR10(
        root=str(args.data_dir), train=False, download=True, transform=transform
    )
    if args.test_limit:
        test_set = Subset(test_set, range(min(args.test_limit, len(test_set))))
    test_loader = make_loader(test_set, args.batch_size, args.workers, shuffle=False)

    test_logits, test_labels, elapsed = collect_logits(model, test_loader, device)
    metrics = compute_metrics(test_logits, test_labels)

    print("\n=== Teacher test metrics ===")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    print(f"Eval time:       {elapsed:.1f}s for {len(test_set)} images")

    if metrics["accuracy"] < 0.90:
        print(
            "\nWARNING: accuracy is far below the model card's 94.98%. "
            "Check normalization, class order, input size, and model.eval()."
        )
    elif abs(metrics["accuracy"] - MODEL_CARD_ACCURACY) > 0.01:
        print(
            "\nNOTE: accuracy differs from the model card by more than 1 point. "
            "Record the preprocessing and checkpoint version."
        )

    report = {
        "model_name": args.model_name,
        "checkpoint_url": args.checkpoint_url,
        "model_card_expected_accuracy": MODEL_CARD_ACCURACY,
        "dataset": "CIFAR-10",
        "split": "official test",
        "test_images": len(test_set),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix_true_rows_predicted_columns": metrics[
            "confusion_matrix_true_rows_predicted_columns"
        ],
        "normalization": {"mean": list(mean), "std": list(std)},
        "input_size": list(input_size),
        "device": str(device),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "warning": (
            "The teacher was pretrained on the 50k CIFAR-10 train set. "
            "Any accuracy computed on a split of that set is in-sample; "
            "this report uses the official 10k test set."
        ),
    }

    (args.output_dir / "teacher_test_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    torch.save(
        {
            "logits": test_logits,
            "labels": test_labels,
            "classes": CIFAR10_CLASSES,
        },
        args.output_dir / "teacher_test_logits.pt",
    )
    write_confusion_csv(
        args.output_dir / "confusion_matrix.csv",
        metrics["confusion_matrix_true_rows_predicted_columns"],
    )

    print(f"\nSaved metrics, test logits, and confusion matrix to {args.output_dir}")

    if args.cache_train_logits:
        print("\nCaching logits for the 50k train set (used for KD training)...")
        train_set = datasets.CIFAR10(
            root=str(args.data_dir), train=True, download=True, transform=transform
        )
        train_loader = make_loader(train_set, args.batch_size, args.workers, shuffle=False)
        train_logits, train_labels, train_elapsed = collect_logits(model, train_loader, device)
        torch.save(
            {
                "logits": train_logits,
                "labels": train_labels,
                "classes": CIFAR10_CLASSES,
            },
            args.output_dir / "teacher_train_logits.pt",
        )
        print(f"Cached 50k train logits in {train_elapsed:.1f}s")
        print(f"Saved to {args.output_dir / 'teacher_train_logits.pt'}")

    print(
        "\nDone. For KD, load the cached logits instead of running the teacher every epoch:\n"
        "    cache = torch.load('artifacts/teacher/teacher_train_logits.pt')\n"
        "    teacher_logits = cache['logits'][indices]\n"
        "This is much faster and avoids repeated teacher inference."
    )


if __name__ == "__main__":
    main()
