"""Retrain selected Pareto students, evaluate test once, export ONNX.

Selection uses validation metrics from the search. The test split is evaluated
only after training, once per seed; no test-guided selection is performed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from .data import assert_teacher_matches, build_cifar_data, load_teacher_logits
from .metrics import classification_metrics
from .run_search import evaluate_accuracy, train_candidate
from .search_space import (
    adaptive_alpha,
    build_model,
    capacity_bounds,
    config_from_record,
    enumerate_valid_configs,
    model_size_bytes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    parser.add_argument("--records", required=True, help="candidates.json or pareto.json")
    parser.add_argument("--selection-rule", choices=["paper", "top_accuracy", "knee"], default="paper")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=10.0)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data-root", default="/data/cifar")
    parser.add_argument("--teacher-root", default="/teacher")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--alpha-mode", choices=["adaptive", "fixed", "ce"], default="fixed")
    parser.add_argument("--no-t2", action="store_true")
    parser.add_argument("--strong-aug", action="store_true")
    return parser.parse_args()


def _pareto(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from .nsga2 import pareto_front

    valid = [item for item in records if not item.get("failed") and item.get("metrics")]
    return pareto_front(valid)


def _knee(front: list[dict[str, Any]]) -> dict[str, Any]:
    """Knee by distance to the line joining the accuracy/latency extremes."""
    if len(front) <= 2:
        return max(front, key=lambda item: item["metrics"]["val_accuracy"])
    ordered = sorted(front, key=lambda item: item["metrics"]["latency_ms"])
    low = ordered[0]
    high = ordered[-1]
    x1, y1 = low["metrics"]["latency_ms"], low["metrics"]["val_accuracy"]
    x2, y2 = high["metrics"]["latency_ms"], high["metrics"]["val_accuracy"]
    denominator = math.hypot(x2 - x1, y2 - y1)
    if denominator == 0:
        return max(front, key=lambda item: item["metrics"]["val_accuracy"])
    best = None
    best_distance = -1.0
    for item in front:
        x, y = item["metrics"]["latency_ms"], item["metrics"]["val_accuracy"]
        distance = abs((x2 - x1) * (y1 - y) - (x1 - x) * (y2 - y1)) / denominator
        if distance > best_distance:
            best_distance = distance
            best = item
    if best is None:
        return max(front, key=lambda item: item["metrics"]["val_accuracy"])
    return best


def select_configs(records: list[dict[str, Any]], rule: str, top_k: int) -> list[dict[str, Any]]:
    front = _pareto(records)
    if not front:
        raise RuntimeError("No valid Pareto records")
    if rule == "top_accuracy":
        return sorted(front, key=lambda item: item["metrics"]["val_accuracy"], reverse=True)[:top_k]

    selected: list[dict[str, Any]] = []
    best_accuracy = max(front, key=lambda item: item["metrics"]["val_accuracy"])
    selected.append(best_accuracy)
    if rule == "paper":
        small = [
            item
            for item in front
            if item["metrics"]["params"] <= 250_000
        ]
        if small:
            selected.append(max(small, key=lambda item: item["metrics"]["val_accuracy"]))
        knee = _knee(front)
        selected.append(knee)
    else:
        selected.append(_knee(front))

    unique: list[dict[str, Any]] = []
    seen = set()
    for item in selected:
        if item["config_key"] not in seen:
            unique.append(item)
            seen.add(item["config_key"])
    return unique[:top_k]


@torch.no_grad()
def test_metrics(model, loader, device, num_classes: int) -> dict[str, Any]:
    model.eval()
    truths: list[int] = []
    predictions: list[int] = []
    device_type = "cuda" if device.type == "cuda" else "cpu"
    for images, labels, _indices in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, enabled=device.type == "cuda"):
            logits = model(images)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        truths.extend(labels.tolist())
    return classification_metrics(
        np.asarray(truths), np.asarray(predictions), num_classes=num_classes
    )


def export_onnx(model, path: Path) -> None:
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, 32, 32)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        do_constant_folding=True,
    )
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        reference = model(dummy).detach().numpy()
        output = session.run(None, {"input": dummy.numpy()})[0]
        max_error = float(np.max(np.abs(reference - output)))
        print(f"ONNX check: max abs diff = {max_error:.3e}", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"ONNX check skipped: {type(error).__name__}: {error}", flush=True)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads(Path(args.records).read_text())
    selected = select_configs(records, args.selection_rule, args.top_k)
    print(f"Selected {len(selected)} configs", flush=True)

    valid_configs = enumerate_valid_configs(args.dataset)
    min_params, max_params = capacity_bounds(valid_configs)
    data = build_cifar_data(
        args.dataset,
        args.data_root,
        batch_size=args.batch_size,
        workers=args.workers,
        strong_aug=args.strong_aug,
    )
    teacher = load_teacher_logits(args.dataset, args.teacher_root)
    assert_teacher_matches(data, teacher)
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

    all_results = []
    for record in selected:
        config = config_from_record(record["config"])
        config_name = f"d{config.depth}_{'-'.join(map(str, config.channels))}_{config.kernel}_{config.op}_se{int(config.se)}"
        config_dir = output_dir / config_name
        config_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {config_name} ===", flush=True)
        seed_results = []
        for seed in seeds:
            train_args = SimpleNamespace(
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                temperature=args.temperature,
                seed=seed,
                t2_scale=not args.no_t2,
            )
            if args.alpha_mode == "ce":
                alpha = 1.0
            elif args.alpha_mode == "fixed":
                alpha = 0.8
            else:
                alpha = adaptive_alpha(record["params"], min_params, max_params)
            print(f"  seed {seed}: alpha={alpha:.3f}", flush=True)
            model, val_accuracy, history, train_seconds = train_candidate(
                config, data, teacher, data.num_classes, train_args, alpha, device
            )
            metrics = test_metrics(model, data.test_loader, device, data.num_classes)
            checkpoint_path = config_dir / f"seed{seed}.pt"
            torch.save(model.state_dict(), checkpoint_path)
            result = {
                "config": record["config"],
                "config_key": record["config_key"],
                "seed": seed,
                "alpha": alpha,
                "alpha_mode": args.alpha_mode,
                "t2_scale": not args.no_t2,
                "temperature": args.temperature,
                "epochs": args.epochs,
                "val_accuracy": float(val_accuracy),
                "test_metrics": metrics,
                "params": int(record["params"]),
                "flops": int(record["flops"]),
                "size_bytes": int(model_size_bytes(model)),
                "train_seconds": float(train_seconds),
                "checkpoint": str(checkpoint_path),
            }
            (config_dir / f"seed{seed}_metrics.json").write_text(json.dumps(result, indent=2))
            seed_results.append(result)
            print(
                f"  seed {seed}: val={val_accuracy:.4f} test={metrics['accuracy']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f}",
                flush=True,
            )

        accuracies = [item["test_metrics"]["accuracy"] for item in seed_results]
        f1s = [item["test_metrics"]["macro_f1"] for item in seed_results]
        aggregate = {
            "config": record["config"],
            "config_key": record["config_key"],
            "seeds": seeds,
            "test_accuracy_mean": float(np.mean(accuracies)),
            "test_accuracy_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0,
            "test_macro_f1_mean": float(np.mean(f1s)),
            "test_macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "per_seed": seed_results,
        }
        (config_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
        all_results.append(aggregate)

        if args.export_onnx:
            best_index = int(np.argmax([item["val_accuracy"] for item in seed_results]))
            best_seed = seed_results[best_index]["seed"]
            best_model = build_model(config, data.num_classes)
            best_model.load_state_dict(
                torch.load(config_dir / f"seed{best_seed}.pt", map_location="cpu", weights_only=True)
            )
            export_onnx(best_model, config_dir / "model.onnx")

    summary = {
        "dataset": args.dataset,
        "selection_rule": args.selection_rule,
        "epochs": args.epochs,
        "seeds": seeds,
        "models": all_results,
    }
    (output_dir / "final_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nFINAL_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
