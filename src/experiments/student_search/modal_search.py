"""Modal entry point for the budget-scoped student search."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "cifar-student-search"
app = modal.App(APP_NAME)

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
        "onnx==1.17.0",
        "onnxruntime==1.20.1",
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
def search(
    dataset: str = "cifar10",
    method: str = "nsga2",
    candidates: int = 50,
    population: int = 10,
    generations: int = 5,
    epochs: int = 20,
    seed: int = 1,
    output_name: str = "pilot",
    train_limit: int = 0,
    val_limit: int = 0,
    max_minutes: float = 0.0,
    alpha_override: float = -1.0,
) -> dict:
    output_dir = Path(f"/checkpoints/{dataset}/{method}_{output_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "student_search.run_search",
        "--dataset",
        dataset,
        "--method",
        method,
        "--candidates",
        str(candidates),
        "--population",
        str(population),
        "--generations",
        str(generations),
        "--epochs",
        str(epochs),
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
        "--data-root",
        "/data/cifar",
        "--teacher-root",
        "/teacher",
        "--workers",
        "4",
        "--train-limit",
        str(train_limit),
        "--val-limit",
        str(val_limit),
        "--max-minutes",
        str(max_minutes),
        "--alpha-override",
        str(alpha_override),
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/root"
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)
    student_volume.commit()
    summary_path = output_dir / "summary.json"
    return json.loads(summary_path.read_text())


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
def finalize_run(
    dataset: str = "cifar10",
    records: str = "",
    selection_rule: str = "paper",
    top_k: int = 3,
    epochs: int = 100,
    seeds: str = "1,2,3",
    output_name: str = "final",
    export_onnx: bool = True,
    alpha_mode: str = "fixed",
    no_t2: bool = False,
    strong_aug: bool = False,
) -> dict:
    output_dir = Path(f"/checkpoints/{dataset}/{output_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "student_search.finalize",
        "--dataset",
        dataset,
        "--records",
        records,
        "--selection-rule",
        selection_rule,
        "--top-k",
        str(top_k),
        "--epochs",
        str(epochs),
        "--seeds",
        seeds,
        "--output-dir",
        str(output_dir),
        "--data-root",
        "/data/cifar",
        "--teacher-root",
        "/teacher",
        "--alpha-mode",
        alpha_mode,
    ]
    if no_t2:
        command.append("--no-t2")
    if strong_aug:
        command.append("--strong-aug")
    if export_onnx:
        command.append("--export-onnx")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/root"
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)
    student_volume.commit()
    summary_path = output_dir / "final_summary.json"
    return json.loads(summary_path.read_text())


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
def kd_ablation_run(
    dataset: str = "cifar10",
    config_file: str = "",
    variants: str = "ce,fixed,adaptive,reversed",
    epochs: int = 50,
    seeds: str = "1,2",
    output_name: str = "ablation",
    evaluate_test: bool = True,
) -> list:
    output_dir = Path(f"/checkpoints/{dataset}/kd_{output_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "student_search.run_kd_ablation",
        "--dataset",
        dataset,
        "--variants",
        variants,
        "--epochs",
        str(epochs),
        "--seeds",
        seeds,
        "--output-dir",
        str(output_dir),
        "--data-root",
        "/data/cifar",
        "--teacher-root",
        "/teacher",
        "--workers",
        "4",
    ]
    if config_file:
        command.extend(["--config-file", config_file])
    if evaluate_test:
        command.append("--evaluate-test")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/root"
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)
    student_volume.commit()
    summary_path = output_dir / "kd_ablation_summary.json"
    return json.loads(summary_path.read_text())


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
def kd_probe_run(
    dataset: str = "cifar10",
    variants: str = "ce,a090_t4,a095_t4,a090_t10,a095_t10",
    epochs: int = 30,
    seed: int = 1,
    output_name: str = "probe",
    no_t2: bool = False,
    config_json: str = "",
) -> list:
    output_dir = Path(f"/checkpoints/{dataset}/kd_{output_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "student_search.run_kd_probe",
        "--dataset",
        dataset,
        "--variants",
        variants,
        "--epochs",
        str(epochs),
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
        "--data-root",
        "/data/cifar",
        "--teacher-root",
        "/teacher",
        "--workers",
        "4",
    ]
    if no_t2:
        command.append("--no-t2")
    if config_json:
        command.extend(["--config-json", config_json])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "/root"
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=environment)
    student_volume.commit()
    return json.loads((output_dir / "kd_probe_summary.json").read_text())


@app.local_entrypoint()
def main(
    dataset: str = "cifar10",
    method: str = "nsga2",
    candidates: int = 50,
    population: int = 10,
    generations: int = 5,
    epochs: int = 20,
    seed: int = 1,
    output_name: str = "pilot",
    train_limit: int = 0,
    val_limit: int = 0,
    max_minutes: float = 0.0,
    mode: str = "search",
    records: str = "",
    selection_rule: str = "paper",
    top_k: int = 3,
    seeds: str = "1,2,3",
    export_onnx: bool = True,
    config_file: str = "",
    variants: str = "ce,fixed,adaptive,reversed",
    evaluate_test: bool = True,
    probe_variants: str = "ce,a090_t4,a095_t4,a090_t10,a095_t10",
    probe_no_t2: bool = False,
    probe_config_json: str = "",
    alpha_override: float = -1.0,
    finalize_alpha_mode: str = "fixed",
    finalize_no_t2: bool = False,
    finalize_strong_aug: bool = False,
) -> None:
    if mode == "finalize":
        if not records:
            raise ValueError("--records is required for finalize mode")
        result = finalize_run.remote(
            dataset=dataset,
            records=records,
            selection_rule=selection_rule,
            top_k=top_k,
            epochs=epochs,
            seeds=seeds,
            output_name=output_name,
            export_onnx=export_onnx,
            alpha_mode=finalize_alpha_mode,
            no_t2=finalize_no_t2,
            strong_aug=finalize_strong_aug,
        )
        print("RESULT " + json.dumps(result, indent=2), flush=True)
        return
    if mode == "kd":
        result = kd_ablation_run.remote(
            dataset=dataset,
            config_file=config_file,
            variants=variants,
            epochs=epochs,
            seeds=seeds,
            output_name=output_name,
            evaluate_test=evaluate_test,
        )
        print("RESULT " + json.dumps(result, indent=2), flush=True)
        return
    if mode == "probe":
        result = kd_probe_run.remote(
            dataset=dataset,
            variants=probe_variants,
            epochs=epochs,
            seed=seed,
            output_name=output_name,
            no_t2=probe_no_t2,
            config_json=probe_config_json,
        )
        print("RESULT " + json.dumps(result, indent=2), flush=True)
        return

    if method == "nsga2" and population * generations != candidates:
        print(
            f"warning: population*generations={population * generations} "
            f"but candidates={candidates}",
            flush=True,
        )
    result = search.remote(
        dataset=dataset,
        method=method,
        candidates=candidates,
        population=population,
        generations=generations,
        epochs=epochs,
        seed=seed,
        output_name=output_name,
        train_limit=train_limit,
        val_limit=val_limit,
        max_minutes=max_minutes,
        alpha_override=alpha_override,
    )
    print("RESULT " + json.dumps(result, indent=2), flush=True)
