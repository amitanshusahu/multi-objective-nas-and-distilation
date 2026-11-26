"""E1: CE-only vs fixed KD vs adaptive KD vs reversed KD at a fixed architecture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import assert_teacher_matches, build_cifar_data, load_teacher_logits
from .finalize import test_metrics
from .run_search import train_candidate
from .search_space import (
    StudentConfig,
    adaptive_alpha,
    build_model,
    capacity_bounds,
    config_from_record,
    enumerate_valid_configs,
    model_size_bytes,
    profile_config,
)

DEFAULT_CONFIG = StudentConfig(depth=3, channels=(32, 64, 128), kernel=3, op="regular", se=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    parser.add_argument("--config-file", default="")
    parser.add_argument("--variants", default="ce,fixed,adaptive,reversed")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=10.0)
    parser.add_argument("--seeds", default="1,2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", default="/data/cifar")
    parser.add_argument("--teacher-root", default="/teacher")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--evaluate-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.config_file:
        payload = json.loads(Path(args.config_file).read_text())
        config = config_from_record(payload.get("config", payload))
    else:
        config = DEFAULT_CONFIG

    valid_configs = enumerate_valid_configs(args.dataset)
    min_params, max_params = capacity_bounds(valid_configs)
    data = build_cifar_data(
        args.dataset, args.data_root, batch_size=args.batch_size, workers=args.workers
    )
    teacher = load_teacher_logits(args.dataset, args.teacher_root)
    assert_teacher_matches(data, teacher)
    num_classes = data.num_classes

    params = profile_config(config, num_classes)["params"]
    flops = profile_config(config, num_classes)["flops"]
    adaptive = adaptive_alpha(params, min_params, max_params)
    alphas = {
        "ce": 1.0,
        "fixed": 0.8,
        "adaptive": adaptive,
        "reversed": 1.6 - adaptive,
    }
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

    print(
        f"config={config} params={params:,} adaptive_alpha={adaptive:.3f} "
        f"variants={variants} seeds={seeds}",
        flush=True,
    )
    results = []
    for variant in variants:
        if variant not in alphas:
            raise ValueError(f"unknown variant {variant}")
        for seed in seeds:
            train_args = SimpleNamespace(
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                temperature=args.temperature,
                seed=seed,
            )
            print(f"\n=== {variant} seed={seed} alpha={alphas[variant]:.3f} ===", flush=True)
            model, val_accuracy, history, train_seconds = train_candidate(
                config, data, teacher, num_classes, train_args, alphas[variant], device
            )
            record = {
                "variant": variant,
                "seed": seed,
                "alpha": alphas[variant],
                "temperature": args.temperature,
                "epochs": args.epochs,
                "config": {
                    "depth": config.depth,
                    "channels": list(config.channels),
                    "kernel": config.kernel,
                    "op": config.op,
                    "se": config.se,
                },
                "params": int(params),
                "flops": int(flops),
                "size_bytes": int(model_size_bytes(model)),
                "val_accuracy": float(val_accuracy),
                "train_seconds": float(train_seconds),
            }
            if args.evaluate_test:
                record["test_metrics"] = test_metrics(model, data.test_loader, device, num_classes)
            results.append(record)
            (output_dir / f"{variant}_seed{seed}.json").write_text(json.dumps(record, indent=2))
            print(
                f"{variant} seed {seed}: val={val_accuracy:.4f}"
                + (
                    f" test={record['test_metrics']['accuracy']:.4f}"
                    if args.evaluate_test
                    else ""
                ),
                flush=True,
            )

    summary = []
    for variant in variants:
        rows = [item for item in results if item["variant"] == variant]
        accuracies = [item["val_accuracy"] for item in rows]
        entry = {
            "variant": variant,
            "alpha": alphas[variant],
            "seeds": seeds,
            "val_accuracy_mean": float(np.mean(accuracies)),
            "val_accuracy_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0,
            "per_seed": rows,
        }
        if args.evaluate_test:
            test_accuracies = [item["test_metrics"]["accuracy"] for item in rows]
            entry["test_accuracy_mean"] = float(np.mean(test_accuracies))
            entry["test_accuracy_std"] = (
                float(np.std(test_accuracies, ddof=1)) if len(test_accuracies) > 1 else 0.0
            )
        summary.append(entry)
        (output_dir / f"{variant}_summary.json").write_text(json.dumps(entry, indent=2))

    (output_dir / "kd_ablation_summary.json").write_text(json.dumps(summary, indent=2))
    print("KD_ABLATION_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
