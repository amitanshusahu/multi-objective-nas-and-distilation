#!/usr/bin/env python3
"""Fire-and-forget launcher for the deployed teacher-training app.

Spawning an input on a *deployed* app keeps it running no matter what happens
to this client. (An ephemeral `modal run --detach` app is canceled when the
submitting client is killed.)

Usage:
    modal deploy modal_train.py                       # once, or after code changes
    modal run launch_remote.py::main --dataset cifar10 --epochs 200 \
        --run-name cifar10_a100
"""

from __future__ import annotations

import json

import modal

APP_NAME = "cifar-resnet50-teacher"

app = modal.App("cifar-resnet50-teacher-launcher")


@app.local_entrypoint()
def main(
    dataset: str = "cifar10",
    epochs: int = 200,
    batch_size: int = 128,
    save_every: int = 20,
    seed: int = 1,
    run_name: str = "run",
    workers: int = 6,
    resume: bool = True,
):
    train = modal.Function.from_name(APP_NAME, "train")
    call = train.spawn(
        dataset=dataset,
        epochs=epochs,
        batch_size=batch_size,
        save_every=save_every,
        seed=seed,
        run_name=run_name,
        workers=workers,
        resume=resume,
    )
    print(json.dumps({"function_call_id": call.object_id, "run_name": run_name,
                      "dataset": dataset, "epochs": epochs}, indent=2))
