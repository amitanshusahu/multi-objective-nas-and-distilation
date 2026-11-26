"""Compare NSGA-II and random search at equal candidate budget."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from .nsga2 import pareto_front


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nsga2", required=True)
    parser.add_argument("--random", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu-cost-per-hour", type=float, default=2.50)
    return parser.parse_args()


def load_records(path: str) -> list[dict[str, Any]]:
    records = json.loads(Path(path).read_text())
    return [item for item in records if not item.get("failed") and item.get("metrics")]


def caps(records: list[dict[str, Any]]) -> tuple[float, int]:
    latencies = sorted(item["metrics"]["latency_ms"] for item in records)
    sizes = sorted(item["metrics"]["size_bytes"] for item in records)
    return latencies[len(latencies) // 2], sizes[len(sizes) // 2]


def best_under(records: list[dict[str, Any]], latency_cap: float, size_cap: int):
    feasible = [
        item
        for item in records
        if item["metrics"]["latency_ms"] <= latency_cap
        and item["metrics"]["size_bytes"] <= size_cap
    ]
    if not feasible:
        return None, 0
    return max(feasible, key=lambda item: item["metrics"]["val_accuracy"]), len(feasible)


def describe(records: list[dict[str, Any]], latency_cap: float, size_cap: int) -> dict[str, Any]:
    front = pareto_front(records)
    best_accuracy = max(records, key=lambda item: item["metrics"]["val_accuracy"])
    feasible_best, feasible_count = best_under(records, latency_cap, size_cap)
    return {
        "num_records": len(records),
        "pareto_size": len(front),
        "best_val_accuracy": best_accuracy["metrics"]["val_accuracy"],
        "best_val_config": best_accuracy["config"],
        "best_val_latency_ms": best_accuracy["metrics"]["latency_ms"],
        "best_val_size_bytes": best_accuracy["metrics"]["size_bytes"],
        "feasible_count": feasible_count,
        "best_feasible_val_accuracy": (
            feasible_best["metrics"]["val_accuracy"] if feasible_best else None
        ),
        "best_feasible_config": feasible_best["config"] if feasible_best else None,
        "best_feasible_latency_ms": (
            feasible_best["metrics"]["latency_ms"] if feasible_best else None
        ),
        "best_feasible_size_bytes": (
            feasible_best["metrics"]["size_bytes"] if feasible_best else None
        ),
        "front": [
            {
                "config": item["config"],
                "val_accuracy": item["metrics"]["val_accuracy"],
                "latency_ms": item["metrics"]["latency_ms"],
                "size_bytes": item["metrics"]["size_bytes"],
                "params": item["metrics"]["params"],
                "flops": item["metrics"]["flops"],
            }
            for item in sorted(
                front, key=lambda item: item["metrics"]["val_accuracy"], reverse=True
            )
        ],
    }


def main() -> None:
    args = parse_args()
    nsga2_records = load_records(args.nsga2)
    random_records = load_records(args.random)
    all_records = nsga2_records + random_records
    latency_cap, size_cap = caps(all_records)
    nsga2 = describe(nsga2_records, latency_cap, size_cap)
    random = describe(random_records, latency_cap, size_cap)

    nsga2_keys = {item["config_key"] for item in pareto_front(nsga2_records)}
    random_keys = {item["config_key"] for item in pareto_front(random_records)}
    comparison = {
        "latency_cap_ms": latency_cap,
        "size_cap_bytes": size_cap,
        "nsga2": nsga2,
        "random": random,
        "best_accuracy_delta": nsga2["best_val_accuracy"] - random["best_val_accuracy"],
        "best_feasible_delta": (
            (nsga2["best_feasible_val_accuracy"] or 0.0)
            - (random["best_feasible_val_accuracy"] or 0.0)
        ),
        "pareto_size_delta": nsga2["pareto_size"] - random["pareto_size"],
        "pareto_overlap": len(nsga2_keys & random_keys),
        "estimated_search_cost_usd": (
            (sum(item.get("train_seconds", 0.0) for item in all_records) / 3600.0)
            * args.gpu_cost_per_hour
        ),
    }
    Path(args.output).write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
