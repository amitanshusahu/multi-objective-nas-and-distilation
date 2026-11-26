"""Trail 3: one 0.18M SE-inverted-residual student, 600 epochs, fixed KD.

Teacher sees the same augmented batch as the student. This avoids the
clean-logit vs strong-augmentation mismatch in the earlier cached-logit runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from torchvision.models import resnet50

from .data import CIFAR_SPECS, build_cifar_data
from .metrics import classification_metrics
from .se_arch import TRAIL3_CONFIG, SEStudentCNN, profile_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="trail3_se_m")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--temperature", type=float, default=10.0)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", default="/data/cifar")
    parser.add_argument("--teacher-path", default="/teacher/cifar10/cifar10_a100/best.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cached-kd", action="store_true")
    parser.add_argument("--strong-aug", action="store_true")
    parser.add_argument(
        "--cached-logits-path",
        default="/teacher/cifar10/cifar10_a100/teacher_train_logits.pt",
    )
    return parser.parse_args()


def make_teacher(num_classes: int = 10) -> nn.Module:
    model = resnet50(weights=None, zero_init_residual=True)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_teacher(path: str, device: torch.device) -> nn.Module:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    teacher = make_teacher()
    teacher.load_state_dict(state, strict=True)
    teacher.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


class ModelEma:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_parameter, parameter in zip(self.ema.parameters(), model.parameters()):
            ema_parameter.mul_(self.decay).add_(parameter, alpha=1.0 - self.decay)
        for ema_buffer, buffer in zip(self.ema.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def cutmix_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    rng: random.Random,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if alpha <= 0:
        return images, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    batch_size, _, height, width = images.shape
    permutation = torch.randperm(batch_size, device=images.device)
    cut_width = int(width * math.sqrt(1.0 - lam))
    cut_height = int(height * math.sqrt(1.0 - lam))
    if cut_width > 0 and cut_height > 0:
        center_x = rng.randint(0, width - 1)
        center_y = rng.randint(0, height - 1)
        x1 = max(0, center_x - cut_width // 2)
        x2 = min(width, center_x + cut_width // 2)
        y1 = max(0, center_y - cut_height // 2)
        y2 = min(height, center_y + cut_height // 2)
        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (width * height))
    return images, labels, labels[permutation], lam


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    num_classes: int,
    tta: bool = False,
) -> dict:
    model.eval()
    truths: list[int] = []
    predictions: list[int] = []
    device_type = "cuda" if device.type == "cuda" else "cpu"
    for images, labels, _indices in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, enabled=device.type == "cuda"):
            logits = model(images)
            if tta:
                flipped = torch.flip(images, dims=[3])
                logits = 0.5 * (logits + model(flipped))
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        truths.extend(labels.tolist())
    return classification_metrics(
        np.asarray(truths), np.asarray(predictions), num_classes=num_classes
    )


def main() -> None:
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = TRAIL3_CONFIG
    student = SEStudentCNN(config, num_classes=10).to(device)
    profile = profile_model(student)
    print(f"CONFIG {config.key()}", flush=True)
    print(f"PROFILE {json.dumps(profile)}", flush=True)

    data = build_cifar_data(
        "cifar10",
        args.data_root,
        batch_size=args.batch_size,
        workers=args.workers,
        strong_aug=args.strong_aug,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
    )
    if args.cached_kd:
        payload = torch.load(
            args.cached_logits_path, map_location="cpu", weights_only=True
        )
        train_logits = payload["logits"].float()
        teacher = None
        print(f"CACHED_KD logits={tuple(train_logits.shape)}", flush=True)
    else:
        train_logits = None
        teacher = load_teacher(args.teacher_path, device)
    print(
        f"DATA train={len(data.train_loader.dataset)} "
        f"val={len(data.val_loader.dataset)} test={len(data.test_loader.dataset)}",
        flush=True,
    )

    optimizer = SGD(
        student.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(1, args.warmup_epochs))
        progress = float(epoch - args.warmup_epochs) / float(
            max(1, args.epochs - args.warmup_epochs)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = ModelEma(student, decay=args.ema_decay)
    best_ema_accuracy = -1.0
    best_path = output_dir / "best_ema.pt"
    history: list[dict] = []
    started = time.monotonic()

    for epoch in range(args.epochs):
        student.train()
        if teacher is not None:
            teacher.eval()
        running_loss = 0.0
        running_ce = 0.0
        running_kl = 0.0
        seen = 0
        for images, labels, indices in data.train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if args.cached_kd:
                teacher_logits = train_logits[indices].to(device, non_blocking=True)
                labels_a, labels_b, lam = labels, labels, 1.0
            else:
                images, labels_a, labels_b, lam = cutmix_batch(
                    images, labels, rng, alpha=args.cutmix_alpha
                )
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type="cuda", enabled=device.type == "cuda"
                    ):
                        teacher_logits = teacher(images)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type="cuda", enabled=device.type == "cuda"
            ):
                student_logits = student(images)
                ce_a = F.cross_entropy(
                    student_logits, labels_a, label_smoothing=0.1
                )
                ce_b = F.cross_entropy(
                    student_logits, labels_b, label_smoothing=0.1
                )
                ce = lam * ce_a + (1.0 - lam) * ce_b
                kl = F.kl_div(
                    F.log_softmax(student_logits.float() / args.temperature, dim=1),
                    F.softmax(teacher_logits.float() / args.temperature, dim=1),
                    reduction="batchmean",
                )
                # Base paper Eq. (5): no T^2 multiplier
                loss = args.alpha * ce + (1.0 - args.alpha) * kl
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(student)

            batch = int(labels.numel())
            running_loss += float(loss.detach()) * batch
            running_ce += float(ce.detach()) * batch
            running_kl += float(kl.detach()) * batch
            seen += batch

        scheduler.step()
        raw_val = evaluate(student, data.val_loader, device, 10, tta=False)
        ema_val = evaluate(ema.ema, data.val_loader, device, 10, tta=False)
        record = {
            "epoch": epoch + 1,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": running_loss / max(1, seen),
            "ce": running_ce / max(1, seen),
            "kl": running_kl / max(1, seen),
            "val_accuracy_raw": float(raw_val["accuracy"]),
            "val_accuracy_ema": float(ema_val["accuracy"]),
        }
        history.append(record)
        if ema_val["accuracy"] > best_ema_accuracy:
            best_ema_accuracy = float(ema_val["accuracy"])
            torch.save(
                {
                    "state_dict": ema.ema.state_dict(),
                    "config": config.__dict__,
                    "epoch": epoch + 1,
                    "val_accuracy": best_ema_accuracy,
                    "profile": profile,
                },
                best_path,
            )
        print(
            f"EPOCH {epoch + 1:03d}/{args.epochs} lr={record['lr']:.5f} "
            f"loss={record['train_loss']:.4f} ce={record['ce']:.4f} kl={record['kl']:.4f} "
            f"val_raw={record['val_accuracy_raw']:.4f} val_ema={record['val_accuracy_ema']:.4f} "
            f"best={best_ema_accuracy:.4f}",
            flush=True,
        )
        if (epoch + 1) % 20 == 0:
            (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    elapsed = time.monotonic() - started
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    student.load_state_dict(payload["state_dict"])
    standard = evaluate(student, data.test_loader, device, 10, tta=False)
    tta = evaluate(student, data.test_loader, device, 10, tta=True)
    summary = {
        "run_name": args.run_name,
        "config": config.key(),
        "profile": profile,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "t2_scale": False,
        "cached_kd": bool(args.cached_kd),
        "strong_aug": bool(args.strong_aug),
        "cutmix_alpha": args.cutmix_alpha,
        "ema_decay": args.ema_decay,
        "best_ema_val_accuracy": best_ema_accuracy,
        "test_standard": standard,
        "test_tta": tta,
        "train_seconds": float(elapsed),
        "train_minutes": float(elapsed / 60.0),
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (output_dir / "run_config.json").write_text(
        json.dumps(vars(args), indent=2, default=str)
    )
    torch.save(
        {
            "state_dict": student.state_dict(),
            "config": config.__dict__,
            "metrics": summary,
        },
        output_dir / "best_final.pt",
    )
    print("TRAIL3_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
