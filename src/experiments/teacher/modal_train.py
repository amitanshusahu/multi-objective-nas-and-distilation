#!/usr/bin/env python3
"""Modal app: train CIFAR-10/100 ResNet-50 teachers on an A100.

Usage:
    # billing / wiring smoke test (1 epoch, tiny subset)
    MODAL_GPU=A100 modal run modal_train.py --dataset cifar10 --epochs 1 \
        --batch-size 32 --train-limit 512 --test-limit 256 --save-every 1 \
        --run-name a100-smoke

    # data only (CPU, no GPU): download + extract the tars into the volume
    modal run modal_train.py::prepare_data_entrypoint

    # full runs, detached
    MODAL_GPU=A100 modal run --detach modal_train.py --dataset cifar10 \
        --epochs 200 --batch-size 128 --save-every 20 --run-name cifar10_a100
    MODAL_GPU=A100 modal run --detach modal_train.py --dataset cifar100 \
        --epochs 250 --batch-size 128 --save-every 20 --run-name cifar100_a100

Data comes from the TensorFlow GCS mirror (fast, no user upload):
    https://storage.googleapis.com/tensorflow/tf-keras-datasets

Checkpoints land in the `cifar-resnet50-teacher` Modal Volume under
`/checkpoints/<dataset>/<run_name>/`. The CIFAR tars are cached in
`cifar-data-cache` under `/data/cifar`, so repeat runs never re-download.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "cifar-resnet50-teacher"
TRAIN_SCRIPT = Path(__file__).with_name("train_resnet50_cifar.py")

GCS_BASE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets"
DATA_DIR = "/data/cifar"

# Default to A100; set MODAL_GPU=none for a free CPU smoke test.
GPU = os.environ.get("MODAL_GPU", "A100")
if GPU.lower() in {"none", "cpu", ""}:
    GPU = None

DATASET_TARS = {
    "cifar10": {
        "tar": "cifar-10-python.tar.gz",
        "extracted": "cifar-10-batches-py",
        "num_classes": 10,
        "md5": "c58f30108f718f92721af3b95e74349a",
        "meta_file": "batches.meta",
        "required": ["data_batch_1", "data_batch_2", "data_batch_3",
                     "data_batch_4", "data_batch_5", "test_batch", "batches.meta"],
    },
    "cifar100": {
        "tar": "cifar-100-python.tar.gz",
        "extracted": "cifar-100-python",
        "num_classes": 100,
        "md5": "eb9058c3a382ffc7106e4002c42a8d85",
        "meta_file": "meta",
        "required": ["train", "test", "meta"],
    },
}

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name("cifar-data-cache", create_if_missing=True)
ckpt_volume = modal.Volume.from_name("cifar-resnet50-teacher", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy==1.26.4",
        index_url="https://pypi.org/simple",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_file(str(TRAIN_SCRIPT), "/root/train_resnet50_cifar.py")
)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    print(f"Downloading {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    started = time.perf_counter()
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        last_log = 0.0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            now = time.perf_counter()
            if now - last_log > 5:
                last_log = now
                pct = (100.0 * done / total) if total else 0.0
                mbs = done / 2**20 / max(now - started, 1e-6)
                print(f"  {done / 2**20:.1f} MB ({pct:.0f}%) {mbs:.1f} MB/s", flush=True)
    tmp.replace(dest)
    elapsed = time.perf_counter() - started
    print(f"  done in {elapsed:.1f}s ({dest.stat().st_size / 2**20:.1f} MB)", flush=True)


def _ensure_dataset(name: str) -> dict:
    """Download (once) and extract one CIFAR dataset into DATA_DIR."""
    spec = DATASET_TARS[name]
    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / spec["tar"]
    extracted = data_dir / spec["extracted"]
    report: dict = {"dataset": name, "data_dir": str(data_dir)}

    if extracted.exists() and all((extracted / f).exists() for f in spec["required"]):
        report["status"] = "already_extracted"
    else:
        if not tar_path.exists() or tar_path.stat().st_size < 100_000_000:
            _download(f"{GCS_BASE}/{spec['tar']}", tar_path)
        else:
            print(f"Using cached {tar_path} ({tar_path.stat().st_size} bytes)", flush=True)
        digest = _md5(tar_path)
        report["md5"] = digest
        report["md5_expected"] = spec["md5"]
        report["md5_ok"] = digest == spec["md5"]
        if not report["md5_ok"]:
            raise RuntimeError(f"MD5 mismatch for {tar_path}: {digest} != {spec['md5']}")
        print(f"Extracting {tar_path}", flush=True)
        with tarfile.open(tar_path, "r:gz") as archive:
            archive.extractall(data_dir)
        report["status"] = "downloaded_and_extracted"

    # Verify the extracted layout really loads.
    with (extracted / spec["meta_file"]).open("rb") as handle:
        meta = pickle.load(handle, encoding="bytes")
    label_key = b"label_names" if b"label_names" in meta else b"fine_label_names"
    labels = meta.get(label_key)
    report["label_count"] = len(labels) if labels is not None else None
    missing = [f for f in spec["required"] if not (extracted / f).exists()]
    report["missing_files"] = missing
    if missing:
        raise RuntimeError(f"{name}: missing files after extraction: {missing}")
    if report["label_count"] != spec["num_classes"]:
        raise RuntimeError(
            f"{name}: label count {report['label_count']} != {spec['num_classes']}"
        )
    report["tar_bytes"] = tar_path.stat().st_size
    print(f"{name} ready: {json.dumps(report)}", flush=True)
    return report


def _build_stats(dataset: str, run_name: str, output_dir: Path, test_limit: int,
                 stats: dict) -> None:
    """Params, forward FLOPs, fp32->fp16 export, and a real fp16 accuracy check.

    Runs inside the Modal container (needs torch). Mutates `stats` in place.
    """
    import torch
    from torch.utils.data import DataLoader
    from torch.utils.flop_counter import FlopCounterMode
    from torchvision import transforms

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import train_resnet50_cifar as trainer

    best_path = output_dir / "best.pt"
    if not best_path.exists():
        stats["error"] = "best.pt missing"
        print("MODEL_STATS " + json.dumps(stats), flush=True)
        return

    spec = trainer.DATASET_SPECS[dataset]
    num_classes = spec["num_classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model = trainer.make_resnet50(num_classes).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])

    params = sum(p.numel() for p in model.parameters())
    stats["parameters"] = int(params)
    stats["parameters_trainable"] = int(
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )
    stats["parameters_millions"] = round(params / 1e6, 3)

    with torch.no_grad():
        dummy = torch.randn(1, 3, 32, 32, device=device)
        counter = FlopCounterMode(display=False)
        with counter:
            model(dummy)
        forward_flops = counter.get_total_flops()
    stats["forward_flops"] = int(forward_flops)
    stats["forward_gflops"] = round(forward_flops / 1e9, 3)
    stats["forward_gmacs"] = round(forward_flops / 2 / 1e9, 3)
    stats["input_shape"] = [1, 3, 32, 32]

    # fp16 copy of the EMA best -- this is what the KD pipeline consumes.
    half_state = {
        key: (value.to(torch.float16) if value.is_floating_point() else value.clone())
        for key, value in checkpoint["state_dict"].items()
    }
    fp16_checkpoint = dict(checkpoint)
    fp16_checkpoint["state_dict"] = half_state
    fp16_checkpoint["precision"] = "float16"
    fp16_path = output_dir / "best_fp16.pt"
    torch.save(fp16_checkpoint, fp16_path)

    # Verify the fp16 file reproduces the fp32 accuracy on the real test set.
    verify_model = trainer.make_resnet50(num_classes).to(device)
    verify_model.load_state_dict({k: v.float() for k, v in half_state.items()}, strict=True)
    test_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(spec["mean"], spec["std"])]
    )
    test_set = spec["cls"](root=DATA_DIR, train=False, download=False, transform=test_transform)
    if test_limit:
        test_set = torch.utils.data.Subset(test_set, range(test_limit))
    test_loader = DataLoader(
        test_set, batch_size=256, shuffle=False, num_workers=4, pin_memory=True
    )
    verify_acc = trainer.evaluate(verify_model, test_loader, device, tta=False)
    stats["fp16_checkpoint_standard_accuracy"] = round(verify_acc, 6)
    stats["fp32_standard_accuracy"] = round(
        float(checkpoint.get("standard_accuracy", float("nan"))), 6
    )

    stats["fp32_bytes"] = best_path.stat().st_size
    stats["fp32_mb"] = round(best_path.stat().st_size / 2**20, 2)
    stats["fp16_bytes"] = fp16_path.stat().st_size
    stats["fp16_mb"] = round(fp16_path.stat().st_size / 2**20, 2)
    stats["weights_only_fp16_mb"] = round(
        sum(v.numel() * v.element_size() for v in half_state.values()
            if v.is_floating_point()) / 2**20,
        2,
    )
    (output_dir / "model_stats.json").write_text(json.dumps(stats, indent=2))
    print("MODEL_STATS " + json.dumps(stats), flush=True)


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=3600,
    retries=2,
    volumes={"/data": data_volume},
)
def prepare_data(datasets: str = "cifar10,cifar100") -> dict:
    """Download + extract the CIFAR tars into the data volume. No GPU."""
    reports = {}
    for name in [d.strip() for d in datasets.split(",") if d.strip()]:
        reports[name] = _ensure_dataset(name)
    data_volume.commit()
    out = {"prepared": reports}
    print("PREPARE_JSON " + json.dumps(out), flush=True)
    return out


@app.function(
    image=image,
    gpu=GPU,
    timeout=36000,          # 10 hours: covers 250 epochs plus logits export
    cpu=8.0,
    memory=32768,
    retries=2,
    min_containers=0,
    volumes={"/data": data_volume, "/checkpoints": ckpt_volume},
)
def train(
    dataset: str = "cifar10",
    epochs: int = 150,
    batch_size: int = 128,
    save_every: int = 20,
    seed: int = 1,
    train_limit: int = 0,
    test_limit: int = 0,
    run_name: str = "full",
    resume: bool = True,
    workers: int = 6,
) -> dict:
    import torch

    output_dir = Path("/checkpoints") / dataset / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"GPU: {gpu_name}", flush=True)

    command = [
        sys.executable,
        "/root/train_resnet50_cifar.py",
        "--dataset",
        dataset,
        "--data-source",
        "torchvision",
        "--data-dir",
        DATA_DIR,
        "--data-url-base",
        GCS_BASE,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--workers",
        str(workers),
        "--save-every",
        str(save_every),
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
        "--export-logits",
    ]
    if train_limit:
        command += ["--train-limit", str(train_limit)]
    if test_limit:
        command += ["--test-limit", str(test_limit)]
    if resume:
        command += ["--resume"]

    print("RUNNING:", " ".join(command), flush=True)
    try:
        subprocess.run(command, check=True)
        run_status = "ok"
    except subprocess.CalledProcessError as exc:
        run_status = f"failed_exit_{exc.returncode}"
        raise
    finally:
        ckpt_volume.commit()

    # ---------------------------------------------------------------- stats
    # Parameter count, forward FLOPs, fp32 -> fp16 conversion + verification.
    # Non-fatal: training results are already committed above.
    stats: dict = {"dataset": dataset, "run_name": run_name, "gpu": gpu_name}
    try:
        _build_stats(dataset, run_name, output_dir, test_limit, stats)
    except Exception as exc:  # noqa: BLE001 - never lose a finished training run
        import traceback

        traceback.print_exc()
        stats["error"] = f"{type(exc).__name__}: {exc}"
        (output_dir / "model_stats.json").write_text(json.dumps(stats, indent=2))
    else:
        print("MODEL_STATS " + json.dumps(stats), flush=True)

    ckpt_volume.commit()

    # -------------------------------------------------------------- summary
    result = {
        "dataset": dataset,
        "epochs": epochs,
        "run_name": run_name,
        "status": run_status,
        "gpu": gpu_name,
        "model_stats": stats,
        "artifacts": {},
    }
    for name in (
        "final_metrics.json",
        "timing.json",
        "history.json",
        "run_config.json",
        "logits_manifest.json",
        "model_stats.json",
        "best.pt",
        "best_fp16.pt",
        "teacher_train_logits.pt",
        "teacher_test_logits.pt",
    ):
        path = output_dir / name
        if path.exists():
            result["artifacts"][name] = {
                "path": str(path),
                "bytes": path.stat().st_size,
            }
    final_path = output_dir / "final_metrics.json"
    if final_path.exists():
        result["final_metrics"] = json.loads(final_path.read_text())
    history_path = output_dir / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text())
        result["epochs_completed"] = len(history)
        if history:
            result["last_epoch"] = history[-1]
    timing_path = output_dir / "timing.json"
    if timing_path.exists():
        result["timing"] = json.loads(timing_path.read_text())
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        result["environment"] = config.get("environment")
        result["train_images"] = config.get("train_images")
        result["test_images"] = config.get("test_images")

    (output_dir / "modal_result.json").write_text(json.dumps(result, indent=2))
    ckpt_volume.commit()
    print("RESULT_JSON " + json.dumps(result), flush=True)
    return result


@app.local_entrypoint()
def prepare_data_entrypoint(datasets: str = "cifar10,cifar100"):
    print(json.dumps(prepare_data.remote(datasets=datasets), indent=2))


@app.local_entrypoint()
def main(
    dataset: str = "cifar10",
    epochs: int = 150,
    batch_size: int = 128,
    save_every: int = 20,
    seed: int = 1,
    train_limit: int = 0,
    test_limit: int = 0,
    run_name: str = "full",
    resume: bool = True,
    workers: int = 6,
):
    result = train.remote(
        dataset=dataset,
        epochs=epochs,
        batch_size=batch_size,
        save_every=save_every,
        seed=seed,
        train_limit=train_limit,
        test_limit=test_limit,
        run_name=run_name,
        resume=resume,
        workers=workers,
    )
    print(json.dumps(result, indent=2))
