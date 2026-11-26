"""Modal entry point for Trail 3 (single SE-inverted-residual student)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("cifar-trail3-se")

data_volume = modal.Volume.from_name("cifar-data-cache")
teacher_volume = modal.Volume.from_name("cifar-resnet50-teacher")
student_volume = modal.Volume.from_name("cifar-student-search", create_if_missing=True)

LOCAL_DIR = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy==1.26.4",
        index_url="https://pypi.org/simple",
    )
    .add_local_dir(str(LOCAL_DIR), remote_path="/root/student_search")
)


@app.function(
    image=image,
    gpu="A100",
    cpu=8,
    memory=32768,
    timeout=7200,
    retries=1,
    volumes={
        "/data": data_volume,
        "/teacher": teacher_volume,
        "/checkpoints": student_volume,
    },
)
def run_trail3(
    run_name: str = "trail3_se_m",
    epochs: int = 600,
    batch_size: int = 128,
    smoke: bool = False,
    seed: int = 1,
    cached_kd: bool = False,
    strong_aug: bool = False,
    smoke_epochs: int = 5,
) -> dict:
    output_dir = Path(f"/checkpoints/cifar10/{run_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "student_search.train_se_trail3",
        "--run-name",
        run_name,
        "--epochs",
        str(smoke_epochs if smoke else epochs),
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
        "--data-root",
        "/data/cifar",
        "--teacher-path",
        "/teacher/cifar10/cifar10_a100/best.pt",
    ]
    if smoke:
        command.extend(
            ["--train-limit", "512", "--val-limit", "256", "--test-limit", "256"]
        )
    if cached_kd:
        command.append("--cached-kd")
    if strong_aug:
        command.append("--strong-aug")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/root"
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)
    student_volume.commit()
    return json.loads((output_dir / "metrics.json").read_text())


@app.local_entrypoint()
def main(
    run_name: str = "trail3_se_m",
    epochs: int = 600,
    batch_size: int = 128,
    smoke: bool = False,
    seed: int = 1,
    cached_kd: bool = False,
    strong_aug: bool = False,
    smoke_epochs: int = 5,
) -> None:
    result = run_trail3.remote(
        run_name=run_name,
        epochs=epochs,
        batch_size=batch_size,
        smoke=smoke,
        seed=seed,
        cached_kd=cached_kd,
        strong_aug=strong_aug,
        smoke_epochs=smoke_epochs,
    )
    print("RESULT " + json.dumps(result, indent=2), flush=True)
