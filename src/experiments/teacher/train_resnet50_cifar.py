#!/usr/bin/env python3
"""Strong CIFAR-10/100 ResNet-50 teacher trainer.

Goal: beat the base paper's teacher accuracies (CIFAR-10 95.54%, CIFAR-100
78.29%) with a single ResNet-50, using a modern CIFAR recipe:
  - CIFAR stem (3x3 stride-1, no max-pool)
  - SGD + Nesterov + cosine schedule with warmup
  - RandAugment + random crop/flip + random erasing
  - CutMix + label smoothing
  - EMA weights
  - mixed precision
  - horizontal-flip TTA at evaluation

Realistic expectations (single ResNet-50, no extra data, no ensemble):
  - CIFAR-10:  ~96.5-97.2%
  - CIFAR-100: ~81-83%
99% is not achievable for a standard ResNet-50 on either dataset. Do not
promise it.

Usage:
    python train_resnet50_cifar.py --dataset cifar10 --epochs 200
    python train_resnet50_cifar.py --dataset cifar100 --epochs 250

Smoke test:
    python train_resnet50_cifar.py --dataset cifar10 --epochs 1 \
        --train-limit 2000 --test-limit 500 --batch-size 32 --no-amp

Outputs (in --output-dir):
    best.pt          EMA weights + raw weights + config + accuracy
    last.pt          resumable checkpoint (every --save-every epochs)
    history.json     per-epoch train/test metrics
    run_config.json  exact arguments and environment
    final_metrics.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet50

DATASET_SPECS = {
    "cifar10": {
        "num_classes": 10,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "cls": datasets.CIFAR10,
        "tar": "cifar-10-python.tar.gz",
        "extracted": "cifar-10-batches-py",
    },
    "cifar100": {
        "num_classes": 100,
        "mean": (0.5071, 0.4865, 0.4409),
        "std": (0.2673, 0.2564, 0.2762),
        "cls": datasets.CIFAR100,
        "tar": "cifar-100-python.tar.gz",
        "extracted": "cifar-100-python",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASET_SPECS), default="cifar10")
    parser.add_argument(
        "--data-source",
        choices=["torchvision", "hf"],
        default="torchvision",
        help="torchvision downloads the original tar; hf uses the Hugging Face parquet mirror.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--data-url-base",
        default="https://cave.cs.toronto.edu/kriz",
        help="Base URL for the CIFAR tar; the default avoids the slow Toronto redirect.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/resnet50"))
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Where best.pt/last.pt go. Defaults to --output-dir.",
    )
    parser.add_argument(
        "--export-logits",
        action="store_true",
        help="After training, save teacher train/test logits (small, KD-ready) to --output-dir.",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--randaugment-n", type=int, default=2)
    parser.add_argument("--randaugment-m", type=int, default=9)
    parser.add_argument("--random-erasing", type=float, default=0.25)
    parser.add_argument("--cutmix", type=float, default=1.0, help="CutMix alpha; 0 disables")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp alpha; 0 disables")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-randaugment", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--no-tta", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_resnet50(num_classes: int) -> nn.Module:
    model = resnet50(weights=None, zero_init_residual=True)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_scaler(use_amp: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=use_amp)


def autocast_ctx(use_amp: bool):
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return torch.amp.autocast(device_type, enabled=use_amp)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=use_amp)


class ModelEma:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = self.decay
        for ema_value, model_value in zip(
            self.ema.state_dict().values(), model.state_dict().values()
        ):
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(decay).add_(model_value.detach(), alpha=1.0 - decay)
            else:
                ema_value.copy_(model_value)


def make_targets(labels: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    targets = torch.zeros(labels.size(0), num_classes, device=labels.device)
    targets.scatter_(1, labels.unsqueeze(1), 1.0)
    if smoothing > 0:
        targets = targets * (1.0 - smoothing) + smoothing / num_classes
    return targets


def mix_batch(images, targets, cutmix_alpha: float, mixup_alpha: float):
    """Apply CutMix or MixUp to a batch, returning mixed images and soft targets."""
    batch_size, _, height, width = images.shape
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < 0.5)

    if use_cutmix:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        index = torch.randperm(batch_size, device=images.device)
        cut_ratio = math.sqrt(1.0 - lam)
        cut_w = int(width * cut_ratio)
        cut_h = int(height * cut_ratio)
        center_x = np.random.randint(width)
        center_y = np.random.randint(height)
        x1 = np.clip(center_x - cut_w // 2, 0, width)
        x2 = np.clip(center_x + cut_w // 2, 0, width)
        y1 = np.clip(center_y - cut_h // 2, 0, height)
        y2 = np.clip(center_y + cut_h // 2, 0, height)
        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (height * width))
        targets = lam * targets + (1.0 - lam) * targets[index]
    elif mixup_alpha > 0:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        index = torch.randperm(batch_size, device=images.device)
        images = lam * images + (1.0 - lam) * images[index]
        targets = lam * targets + (1.0 - lam) * targets[index]

    return images, targets


def soft_target_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=1)
    return -(targets * log_probs).sum(dim=1).mean()


@torch.no_grad()
def evaluate(model, loader, device, tta: bool = False) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(images, dims=[3])))
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)


def ensure_cifar_tar(data_dir: Path, dataset: str, url_base: str) -> None:
    """Download the CIFAR tar directly if it is missing.

    torchvision's default URL redirects from www.cs.toronto.edu to
    cave.cs.toronto.edu, which can hang on some runtimes. Downloading the final
    URL directly is more robust. torchvision then verifies the MD5 and extracts
    the existing tar without another network call.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    layout = DATASET_SPECS[dataset]
    extracted = data_dir / layout["extracted"]
    tar_path = data_dir / layout["tar"]
    if extracted.exists():
        return
    if tar_path.exists() and tar_path.stat().st_size < 100_000_000:
        print(f"Removing incomplete {tar_path}", flush=True)
        tar_path.unlink()
    if tar_path.exists():
        print(f"Using existing {tar_path}", flush=True)
        return

    url = f"{url_base.rstrip('/')}/{layout['tar']}"
    print(f"Downloading {url} -> {tar_path}", flush=True)
    torch.hub.download_url_to_file(url, str(tar_path), progress=True)


def make_hf_dataset(dataset: str, split: str, transform):
    """Load CIFAR-10/100 from the Hugging Face parquet mirror.

    The HF dataset is the same CIFAR data, with an `img` (PIL) and `label`
    column. Useful when the Toronto mirror is unreachable.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the HF loader: pip install datasets") from exc

    hf_name = {"cifar10": "uoft-cs/cifar10", "cifar100": "uoft-cs/cifar100"}[dataset]
    hf_split = "train" if split == "train" else "test"
    ds = load_dataset(hf_name, split=hf_split)

    class _HFDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.classes = None
            label_feature = ds.features.get("label")
            if label_feature is not None and hasattr(label_feature, "names"):
                self.classes = list(label_feature.names)

        def __len__(self):
            return len(ds)

        def __getitem__(self, index):
            item = ds[index]
            image = item["img"]
            if not hasattr(image, "convert"):
                import io

                from PIL import Image

                image = Image.open(io.BytesIO(image["bytes"]))
            return transform(image.convert("RGB")), int(item["label"])

    return _HFDataset()


def make_loaders(args, spec):
    train_transforms = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if not args.no_randaugment:
        if not hasattr(transforms, "RandAugment"):
            raise SystemExit("torchvision is too old for RandAugment; upgrade torchvision.")
        train_transforms.append(
            transforms.RandAugment(num_ops=args.randaugment_n, magnitude=args.randaugment_m)
        )
    train_transforms += [
        transforms.ToTensor(),
        transforms.Normalize(spec["mean"], spec["std"]),
    ]
    if args.random_erasing > 0:
        train_transforms.append(transforms.RandomErasing(p=args.random_erasing))

    test_transforms = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(spec["mean"], spec["std"])]
    )

    if args.data_source == "hf":
        train_set = make_hf_dataset(
            args.dataset, "train", transforms.Compose(train_transforms)
        )
        test_set = make_hf_dataset(args.dataset, "test", test_transforms)
    else:
        train_set = spec["cls"](
            root=str(args.data_dir),
            train=True,
            download=True,
            transform=transforms.Compose(train_transforms),
        )
        test_set = spec["cls"](
            root=str(args.data_dir), train=False, download=True, transform=test_transforms
        )

    if args.train_limit:
        train_set = Subset(train_set, range(min(args.train_limit, len(train_set))))
    if args.test_limit:
        test_set = Subset(test_set, range(min(args.test_limit, len(test_set))))

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=max(args.batch_size, 128),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )
    return train_set, test_set, train_loader, test_loader


def make_clean_dataset(args, spec, split: str):
    """CIFAR train/test split with evaluation transforms (no augmentation)."""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(spec["mean"], spec["std"])]
    )
    if args.data_source == "hf":
        dataset = make_hf_dataset(args.dataset, split, transform)
    else:
        dataset = spec["cls"](
            root=str(args.data_dir),
            train=(split == "train"),
            download=True,
            transform=transform,
        )
    if split == "train" and args.train_limit:
        dataset = Subset(dataset, range(min(args.train_limit, len(dataset))))
    if split == "test" and args.test_limit:
        dataset = Subset(dataset, range(min(args.test_limit, len(dataset))))
    return dataset


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        all_logits.append(model(images).float().cpu())
        all_labels.append(labels.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


@torch.no_grad()
def export_teacher_logits(model, args, spec, classes, output_dir: Path, device) -> dict:
    """Save the teacher's clean-image logits. For KD this replaces the checkpoint.

    Train logits are in-sample for the teacher (it was trained on the 50k train
    set), which is normal for KD: they are a fixed soft-target source, not a
    generalization estimate. Test logits are the official 10k test set.
    """
    report = {}
    for split in ("train", "test"):
        dataset = make_clean_dataset(args, spec, split)
        loader = DataLoader(
            dataset,
            batch_size=512,
            shuffle=False,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=False,
        )
        logits, labels = collect_logits(model, loader, device)
        path = output_dir / f"teacher_{split}_logits.pt"
        torch.save(
            {
                "logits": logits.half(),
                "labels": labels,
                "classes": classes,
                "dataset": args.dataset,
                "split": split,
                "normalization": {"mean": spec["mean"], "std": spec["std"]},
            },
            path,
        )
        accuracy = float((logits.argmax(dim=1) == labels).float().mean())
        report[split] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "images": int(labels.numel()),
            "accuracy_on_this_split": accuracy,
        }
        print(
            f"Exported teacher {split} logits: {labels.numel()} images, "
            f"{path.stat().st_size / 2**20:.2f} MB, acc {accuracy:.4f}",
            flush=True,
        )
    return report


def save_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    spec = DATASET_SPECS[args.dataset]
    num_classes = spec["num_classes"]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else output_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = torch.device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.data_source == "torchvision":
        ensure_cifar_tar(args.data_dir, args.dataset, args.data_url_base)
    train_set, test_set, train_loader, test_loader = make_loaders(args, spec)
    classes = getattr(train_set, "classes", None)
    if classes is None and hasattr(train_set, "dataset"):
        classes = getattr(train_set.dataset, "classes", None)

    model = make_resnet50(num_classes).to(device)
    ema = ModelEma(model, decay=args.ema_decay)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )

    def lr_lambda(epoch_index: int) -> float:
        if epoch_index < args.warmup_epochs:
            return (epoch_index + 1) / max(1, args.warmup_epochs)
        progress = (epoch_index - args.warmup_epochs) / max(
            1, args.epochs - args.warmup_epochs
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_scaler(use_amp)

    start_epoch = 0
    best_accuracy = 0.0
    history = []
    resume = args.resume
    last_path = checkpoint_dir / "last.pt"
    if resume and last_path.exists():
        # Our own checkpoint: contains optimizer/scheduler state and metadata.
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("dataset") != args.dataset:
            raise SystemExit(
                f"Checkpoint dataset {checkpoint.get('dataset')} != {args.dataset}; "
                "refusing to resume."
            )
        model.load_state_dict(checkpoint["model"])
        if checkpoint.get("ema"):
            ema.ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_accuracy = checkpoint.get("best_accuracy", 0.0)
        history = checkpoint.get("history", [])
        print(f"Resumed from {last_path} at epoch {start_epoch}")

    run_config = {
        "args": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "dataset": args.dataset,
        "num_classes": num_classes,
        "classes": classes,
        "train_images": len(train_set),
        "test_images": len(test_set),
        "device": str(device),
        "use_amp": use_amp,
        "environment": {
            "python": str(sys.version.split()[0]),
            "platform": str(platform.platform()),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
        },
    }
    save_json(output_dir / "run_config.json", run_config)

    print(f"Dataset: {args.dataset} ({num_classes} classes)")
    print(f"Train images: {len(train_set)} | Test images: {len(test_set)}")
    print(f"Device: {device} | AMP: {use_amp} | Epochs: {args.epochs}")
    print(f"Output: {output_dir}")
    print(f"Checkpoints: {checkpoint_dir}")
    print(
        "Expected range for a single ResNet-50: CIFAR-10 ~96.5-97.2%, "
        "CIFAR-100 ~81-83%. 99% is not realistic."
    )

    timing: dict[str, object] = {
        "train_seconds_total": 0.0,
        "eval_seconds_total": 0.0,
        "checkpoint_seconds_total": 0.0,
        "final_eval_seconds": 0.0,
        "logits_export_seconds": 0.0,
    }
    start_time = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        epoch_start = time.perf_counter()

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            targets = make_targets(labels, num_classes, args.label_smoothing)
            if args.cutmix > 0 or args.mixup > 0:
                images, targets = mix_batch(images, targets, args.cutmix, args.mixup)

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(use_amp):
                logits = model(images)
                loss = soft_target_loss(logits, targets)

            scaler.scale(loss).backward()
            if use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        train_seconds = time.perf_counter() - epoch_start
        timing["train_seconds_total"] += train_seconds
        scheduler.step()
        train_loss = running_loss / max(seen, 1)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "train_seconds": train_seconds,
            "epoch_seconds": train_seconds,
        }
        epoch_seconds = record["epoch_seconds"]

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            eval_start = time.perf_counter()
            raw_accuracy = evaluate(model, test_loader, device, tta=False)
            ema_accuracy = evaluate(ema.ema, test_loader, device, tta=False)
            eval_seconds = time.perf_counter() - eval_start
            timing["eval_seconds_total"] += eval_seconds
            record["eval_seconds"] = eval_seconds
            record["epoch_seconds"] = train_seconds + eval_seconds
            record["raw_accuracy"] = raw_accuracy
            record["ema_accuracy"] = ema_accuracy

            checkpoint_start = time.perf_counter()
            if ema_accuracy > best_accuracy:
                best_accuracy = ema_accuracy
                torch.save(
                    {
                        "state_dict": ema.ema.state_dict(),
                        "dataset": args.dataset,
                        "classes": classes,
                        "num_classes": num_classes,
                        "config": run_config,
                        "epoch": epoch + 1,
                        "test_accuracy": ema_accuracy,
                        "raw_test_accuracy": raw_accuracy,
                        "normalization": {"mean": spec["mean"], "std": spec["std"]},
                    },
                    checkpoint_dir / "best.pt",
                )
                record["best"] = True
            checkpoint_seconds = time.perf_counter() - checkpoint_start
            timing["checkpoint_seconds_total"] += checkpoint_seconds
            record["checkpoint_seconds"] = checkpoint_seconds
            epoch_seconds = record["epoch_seconds"]

            print(
                f"epoch {epoch + 1:3d}/{args.epochs} | loss {train_loss:.4f} | "
                f"raw {raw_accuracy:.4f} | ema {ema_accuracy:.4f} | "
                f"best {best_accuracy:.4f} | {epoch_seconds:.1f}s",
                flush=True,
            )
            print(
                "HERMES_PROGRESS "
                + json.dumps(
                    {
                        "epoch": epoch + 1,
                        "total_epochs": args.epochs,
                        "train_loss": round(train_loss, 4),
                        "raw_accuracy": round(raw_accuracy, 4),
                        "ema_accuracy": round(ema_accuracy, 4),
                        "best_accuracy": round(best_accuracy, 4),
                    }
                ),
                flush=True,
            )
        else:
            print(
                f"epoch {epoch + 1:3d}/{args.epochs} | loss {train_loss:.4f} | "
                f"{epoch_seconds:.1f}s",
                flush=True,
            )

        history.append(record)
        save_json(output_dir / "history.json", history)

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_start = time.perf_counter()
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "best_accuracy": best_accuracy,
                    "dataset": args.dataset,
                    "history": history,
                },
                last_path,
            )
            timing["checkpoint_seconds_total"] += time.perf_counter() - save_start

    total_minutes = (time.perf_counter() - start_time) / 60.0
    print(f"\nTraining complete in {total_minutes:.1f} min")
    print(f"Best EMA accuracy: {best_accuracy:.4f}")

    best_path = checkpoint_dir / "best.pt"
    if best_path.exists():
        # Our own checkpoint: safe to load with weights_only=False.
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        best_model = make_resnet50(num_classes).to(device)
        best_model.load_state_dict(checkpoint["state_dict"])
        final_eval_start = time.perf_counter()
        standard_accuracy = evaluate(best_model, test_loader, device, tta=False)
        tta_accuracy = (
            standard_accuracy
            if args.no_tta
            else evaluate(best_model, test_loader, device, tta=True)
        )
        timing["final_eval_seconds"] = time.perf_counter() - final_eval_start
        print(f"Best checkpoint standard accuracy: {standard_accuracy:.4f}")
        print(f"Best checkpoint TTA accuracy:      {tta_accuracy:.4f}")
        checkpoint["standard_accuracy"] = standard_accuracy
        checkpoint["tta_accuracy"] = tta_accuracy
        torch.save(checkpoint, best_path)
        save_json(
            output_dir / "final_metrics.json",
            {
                "dataset": args.dataset,
                "best_ema_accuracy_during_training": best_accuracy,
                "standard_accuracy": standard_accuracy,
                "tta_accuracy": tta_accuracy,
                "total_minutes": total_minutes,
                "checkpoint_path": str(best_path),
                "checkpoint_bytes": best_path.stat().st_size,
            },
        )

        if args.export_logits:
            logits_start = time.perf_counter()
            logits_report = export_teacher_logits(
                best_model, args, spec, classes, output_dir, device
            )
            timing["logits_export_seconds"] = time.perf_counter() - logits_start
            save_json(output_dir / "logits_manifest.json", logits_report)
            print(
                f"Teacher logits exported in {timing['logits_export_seconds']:.1f}s",
                flush=True,
            )

    timing.update(
        {
            "dataset": args.dataset,
            "epochs_requested": args.epochs,
            "epochs_completed": len(history),
            "best_accuracy": best_accuracy,
            "training_minutes": total_minutes,
            "wall_seconds": time.perf_counter() - start_time,
            "checkpoint_dir": str(checkpoint_dir),
            "output_dir": str(output_dir),
            "best_checkpoint_bytes": best_path.stat().st_size if best_path.exists() else 0,
        }
    )
    save_json(output_dir / "timing.json", timing)

    print("Done.", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # Force exit: persistent DataLoader workers / CUDA cleanup can otherwise
    # keep the process alive after training has finished.
    os._exit(0)


if __name__ == "__main__":
    main()
