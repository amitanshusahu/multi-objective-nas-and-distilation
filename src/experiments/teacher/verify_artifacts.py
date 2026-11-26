#!/usr/bin/env python3
"""Independent verification of the shipped teacher artifacts (CPU only).

Loads best_fp16.pt and the exported logits straight from the Modal volume,
rebuilds the model, re-evaluates on the official CIFAR test set, and prints
MD5s so the local downloads can be compared byte-for-byte.

    modal run --profile amitanshusahu verify_artifacts.py::main
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import modal

app = modal.App("cifar-teacher-verify")

ckpt_volume = modal.Volume.from_name("cifar-resnet50-teacher", create_if_missing=True)
data_volume = modal.Volume.from_name("cifar-data-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy==1.26.4",
        index_url="https://pypi.org/simple",
    )
    .add_local_file(
        Path(__file__).with_name("train_resnet50_cifar.py"),
        "/root/train_resnet50_cifar.py",
    )
)

RUNS = {"cifar10": "/checkpoints/cifar10/cifar10_a100",
        "cifar100": "/checkpoints/cifar100/cifar100_a100"}
FILES = ["best.pt", "best_fp16.pt", "final_metrics.json", "timing.json",
         "history.json", "model_stats.json", "logits_manifest.json", "run_config.json",
         "teacher_train_logits.pt", "teacher_test_logits.pt"]


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@app.function(
    image=image,
    gpu=os.environ.get("MODAL_GPU", "A100"),
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/checkpoints": ckpt_volume, "/data": data_volume},
)
def verify() -> dict:
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms

    sys.path.insert(0, "/root")
    import train_resnet50_cifar as trainer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: dict = {}
    for dataset, run_dir in RUNS.items():
        run_dir = Path(run_dir)
        spec = trainer.DATASET_SPECS[dataset]
        result: dict = {"md5": {}, "bytes": {}}
        for name in FILES:
            path = run_dir / name
            if path.exists():
                result["md5"][name] = _md5(path)
                result["bytes"][name] = path.stat().st_size

        checkpoint = torch.load(run_dir / "best_fp16.pt", map_location="cpu",
                                weights_only=False)
        assert checkpoint.get("precision") == "float16"
        assert checkpoint["dataset"] == dataset
        model = trainer.make_resnet50(spec["num_classes"]).to(device)
        model.load_state_dict({k: v.float() for k, v in checkpoint["state_dict"].items()})
        model.eval()

        dtypes = {v.dtype for v in checkpoint["state_dict"].values() if v.is_floating_point()}
        result["checkpoint_dtypes"] = sorted(str(d) for d in dtypes)
        result["checkpoint_classes"] = len(checkpoint["classes"]) if checkpoint.get("classes") else None
        result["normalization"] = checkpoint["normalization"]

        test_transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize(spec["mean"], spec["std"])]
        )
        test_set = spec["cls"](root="/data/cifar", train=False, download=False,
                              transform=test_transform)
        loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=4)
        result["fp16_standard_accuracy"] = round(
            float(trainer.evaluate(model, loader, device, tta=False)), 6)
        result["fp16_tta_accuracy"] = round(
            float(trainer.evaluate(model, loader, device, tta=True)), 6)

        # fp32 EMA best.pt -- the source of best_fp16.pt, also shipped locally.
        fp32_ckpt = torch.load(run_dir / "best.pt", map_location="cpu",
                               weights_only=False)
        fp32_model = trainer.make_resnet50(spec["num_classes"]).to(device)
        fp32_model.load_state_dict(fp32_ckpt["state_dict"])
        result["fp32_epoch"] = int(fp32_ckpt.get("epoch", -1))
        result["fp32_standard_accuracy"] = round(
            float(trainer.evaluate(fp32_model, loader, device, tta=False)), 6)
        result["fp32_tta_accuracy"] = round(
            float(trainer.evaluate(fp32_model, loader, device, tta=True)), 6)

        for split in ("train", "test"):
            cache = torch.load(run_dir / f"teacher_{split}_logits.pt", weights_only=True)
            logits, labels = cache["logits"], cache["labels"]
            result[f"{split}_logits_shape"] = list(logits.shape)
            result[f"{split}_labels_shape"] = list(labels.shape)
            result[f"{split}_logits_dtype"] = str(logits.dtype)
            result[f"{split}_accuracy_from_file"] = round(
                float((logits.float().argmax(1) == labels).float().mean()), 6)
            result[f"{split}_labels_min_max"] = [int(labels.min()), int(labels.max())]
        out[dataset] = result
        print(f"VERIFY {dataset} " + json.dumps(result), flush=True)
    return out


@app.local_entrypoint()
def main():
    print(json.dumps(verify.remote(), indent=2))
