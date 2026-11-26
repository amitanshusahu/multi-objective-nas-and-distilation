"""Small KD weight/temperature probe at a fixed architecture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .data import assert_teacher_matches, build_cifar_data, load_teacher_logits
from .finalize import test_metrics
from .run_search import train_candidate
from .search_space import (
    StudentConfig,
    adaptive_alpha,
    adaptive_alpha_v2,
    capacity_bounds,
    enumerate_valid_configs,
    profile_config,
)

DEFAULT_CONFIG = StudentConfig(depth=3, channels=(32, 64, 128), kernel=3, op="regular", se=False)


def parse_variant(name: str) -> tuple[float | None, float]:
    if name == "ce":
        return 1.0, 10.0
    if name == "fixed":
        return 0.8, 10.0
    if name == "base":
        return 0.8, 10.0
    if name == "adaptive_t4":
        return None, 4.0
    if name == "adaptive_t10":
        return None, 10.0
    if name == "adaptive_v2_t10":
        return None, 10.0
    # Format: a090_t4 -> alpha=0.90, T=4
    alpha_part, temperature_part = name.split("_")
    alpha = int(alpha_part[1:]) / 100.0
    temperature = float(temperature_part[1:])
    return alpha, temperature


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    parser.add_argument("--variants", default="ce,a090_t4,a095_t4,a090_t10,a095_t10")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", default="/data/cifar")
    parser.add_argument("--teacher-root", default="/teacher")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-t2", action="store_true")
    parser.add_argument("--config-json", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = build_cifar_data(
        args.dataset, args.data_root, batch_size=args.batch_size, workers=args.workers
    )
    teacher = load_teacher_logits(args.dataset, args.teacher_root)
    assert_teacher_matches(data, teacher)
    config = DEFAULT_CONFIG
    if args.config_json:
        from .search_space import config_from_record

        config = config_from_record(json.loads(args.config_json))
    profile = profile_config(config, data.num_classes)
    valid_configs = enumerate_valid_configs(args.dataset)
    min_params, max_params = capacity_bounds(valid_configs)
    adaptive = adaptive_alpha(profile["params"], min_params, max_params)
    adaptive_v2 = adaptive_alpha_v2(profile["params"], min_params, max_params)
    print(
        f"config={config} params={profile['params']:,} "
        f"adaptive_alpha={adaptive:.3f} adaptive_v2={adaptive_v2:.3f}",
        flush=True,
    )

    results = []
    for variant in [item.strip() for item in args.variants.split(",") if item.strip()]:
        alpha, temperature = parse_variant(variant)
        if alpha is None:
            alpha = adaptive_v2 if variant == "adaptive_v2_t10" else adaptive
        train_args = SimpleNamespace(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            temperature=temperature,
            seed=args.seed,
            t2_scale=not args.no_t2,
        )
        print(f"\n=== {variant} alpha={alpha:.3f} T={temperature} ===", flush=True)
        model, val_accuracy, history, train_seconds = train_candidate(
            config, data, teacher, data.num_classes, train_args, alpha, device
        )
        metrics = test_metrics(model, data.test_loader, device, data.num_classes)
        record = {
            "variant": variant,
            "alpha": alpha,
            "temperature": temperature,
            "t2_scale": not args.no_t2,
            "epochs": args.epochs,
            "seed": args.seed,
            "params": profile["params"],
            "flops": profile["flops"],
            "val_accuracy": float(val_accuracy),
            "test_accuracy": float(metrics["accuracy"]),
            "test_macro_f1": float(metrics["macro_f1"]),
            "train_seconds": float(train_seconds),
        }
        results.append(record)
        (output_dir / f"{variant}.json").write_text(json.dumps(record, indent=2))
        print(
            f"{variant}: val={val_accuracy:.4f} test={metrics['accuracy']:.4f} "
            f"f1={metrics['macro_f1']:.4f}",
            flush=True,
        )

    (output_dir / "kd_probe_summary.json").write_text(json.dumps(results, indent=2))
    print("KD_PROBE_SUMMARY " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
