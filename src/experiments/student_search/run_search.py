"""Run a discrete student search (NSGA-II or equal-budget random) on CIFAR.

Search uses validation accuracy, a CPU latency proxy, and model size. The
official test split is never used here; top-k models are retrained and tested
in a separate finalization step.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

from .data import assert_teacher_matches, build_cifar_data, load_teacher_logits
from .kd import capacity_alpha, distillation_loss
from .nsga2 import assign_rank_crowding, pareto_front, select_next, tournament
from .search_space import (
    StudentConfig,
    build_model,
    capacity_bounds,
    config_from_record,
    crossover,
    enumerate_valid_configs,
    mutate,
    random_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    parser.add_argument("--method", choices=["nsga2", "random"], required=True)
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data-root", default="/data/cifar")
    parser.add_argument("--teacher-root", default="/teacher")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--latency-reps", type=int, default=30)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--alpha-override", type=float, default=-1.0)
    return parser.parse_args()


def measure_latency(model: nn.Module, reps: int = 30, warmup: int = 10) -> tuple[float, float]:
    """Batch-1 CPU latency proxy in milliseconds, single thread."""
    model = model.cpu().eval()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    dummy = torch.randn(1, 3, 32, 32)
    try:
        with torch.no_grad():
            for _ in range(warmup):
                model(dummy)
            timings = []
            for _ in range(max(1, reps)):
                start = time.perf_counter()
                model(dummy)
                timings.append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    timings.sort()
    median = timings[len(timings) // 2]
    p95 = timings[min(len(timings) - 1, int(math.ceil(0.95 * len(timings))) - 1)]
    return float(median), float(p95)


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    device_type = "cuda" if device.type == "cuda" else "cpu"
    for images, labels, _indices in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, enabled=device.type == "cuda"):
            logits = model(images)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += int(labels.numel())
    return correct / max(1, total)


def train_candidate(
    config: StudentConfig,
    data,
    teacher: dict[str, Any],
    num_classes: int,
    args: Any,
    alpha: float,
    device: torch.device,
) -> tuple[nn.Module, float, list[dict[str, float]], float]:
    seed = args.seed + zlib.crc32(config.key().encode("utf-8")) % 10_000
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))

    model = build_model(config, num_classes).to(device)
    optimizer = SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    device_type = "cuda" if device.type == "cuda" else "cpu"
    scaler = torch.amp.GradScaler(device_type, enabled=device.type == "cuda")

    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    started = time.monotonic()
    teacher_train = teacher["train_logits"]

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_kl = 0.0
        seen = 0
        for images, labels, indices in data.train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            teacher_batch = teacher_train[indices].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device_type, enabled=device.type == "cuda"):
                logits = model(images)
                loss, ce, kl = distillation_loss(
                    logits,
                    teacher_batch,
                    labels,
                    alpha,
                    args.temperature,
                    t2_scale=getattr(args, "t2_scale", True),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            batch = int(labels.numel())
            running_loss += float(loss.detach().item()) * batch
            running_ce += float(ce.item()) * batch
            running_kl += float(kl.item()) * batch
            seen += batch

        scheduler.step()
        val_accuracy = evaluate_accuracy(model, data.val_loader, device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": running_loss / max(1, seen),
                "ce": running_ce / max(1, seen),
                "kl": running_kl / max(1, seen),
                "val_accuracy": float(val_accuracy),
                "lr": float(scheduler.get_last_lr()[0]),
            }
        )
        if val_accuracy > best_accuracy:
            best_accuracy = float(val_accuracy)
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        print(
            f"    epoch {epoch:02d}/{args.epochs} loss={running_loss / max(1, seen):.4f} "
            f"val={val_accuracy:.4f} best={best_accuracy:.4f}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_accuracy, history, time.monotonic() - started


def evaluate_candidate(
    record: dict[str, Any],
    data,
    teacher: dict[str, Any],
    args: argparse.Namespace,
    min_params: int,
    max_params: int,
    device: torch.device,
) -> dict[str, Any]:
    config = config_from_record(record)
    alpha = (
        args.alpha_override
        if args.alpha_override >= 0.0
        else capacity_alpha(record["params"], min_params, max_params)
    )
    result: dict[str, Any] = {
        "config": {
            "depth": config.depth,
            "channels": list(config.channels),
            "kernel": config.kernel,
            "op": config.op,
            "se": config.se,
        },
        "config_key": config.key(),
        "params": record["params"],
        "flops": record["flops"],
        "size_bytes": record["size_bytes"],
        "alpha": alpha,
        "temperature": args.temperature,
        "method": args.method,
        "seed": args.seed,
        "failed": False,
    }
    try:
        model, val_accuracy, history, train_seconds = train_candidate(
            config, data, teacher, data.num_classes, args, alpha, device
        )
        latency_ms, latency_p95_ms = measure_latency(model, reps=args.latency_reps)
        result["metrics"] = {
            "val_accuracy": float(val_accuracy),
            "latency_ms": latency_ms,
            "latency_p95_ms": latency_p95_ms,
            "size_bytes": int(record["size_bytes"]),
            "params": int(record["params"]),
            "flops": int(record["flops"]),
        }
        result["history"] = history
        result["train_seconds"] = float(train_seconds)
    except Exception as error:  # noqa: BLE001
        result["failed"] = True
        result["error"] = f"{type(error).__name__}: {error}"
        result["metrics"] = {}
        result["history"] = []
        result["train_seconds"] = 0.0
        print(f"    FAILED {config.key()}: {result['error']}", flush=True)
    return result


def make_individual(config: StudentConfig, record: dict[str, Any]) -> dict[str, Any]:
    return {
        "config_key": config.key(),
        "config": {
            "depth": config.depth,
            "channels": list(config.channels),
            "kernel": config.kernel,
            "op": config.op,
            "se": config.se,
        },
        "params": record["params"],
        "flops": record["flops"],
        "size_bytes": record["size_bytes"],
        "metrics": {},
        "failed": False,
    }


def unique_random_configs(
    valid_configs: list[dict[str, Any]],
    count: int,
    rng: random.Random,
    used: set[str] | None = None,
) -> list[StudentConfig]:
    used = set() if used is None else set(used)
    candidates = []
    available = [item for item in valid_configs if item["key"] not in used]
    rng.shuffle(available)
    for item in available[:count]:
        candidates.append(config_from_record(item))
        used.add(item["key"])
    if len(candidates) < count:
        raise ValueError(f"Search space only has {len(available)} unused configs")
    return candidates


def summarize(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    search_seconds: float,
) -> dict[str, Any]:
    valid = [item for item in records if not item.get("failed") and item.get("metrics")]
    failed = [item for item in records if item.get("failed")]
    if not valid:
        return {
            "method": args.method,
            "dataset": args.dataset,
            "num_records": len(records),
            "num_failed": len(failed),
            "pareto_size": 0,
            "search_seconds": search_seconds,
            "error": "all candidates failed",
        }

    pareto = pareto_front(valid)
    latencies = sorted(item["metrics"]["latency_ms"] for item in valid)
    sizes = sorted(item["metrics"]["size_bytes"] for item in valid)
    latency_cap = latencies[len(latencies) // 2]
    size_cap = sizes[len(sizes) // 2]
    feasible = [
        item
        for item in valid
        if item["metrics"]["latency_ms"] <= latency_cap
        and item["metrics"]["size_bytes"] <= size_cap
    ]
    best_accuracy = max(item["metrics"]["val_accuracy"] for item in valid)
    best_feasible = (
        max(item["metrics"]["val_accuracy"] for item in feasible) if feasible else None
    )
    return {
        "method": args.method,
        "dataset": args.dataset,
        "num_records": len(records),
        "num_failed": len(failed),
        "num_valid": len(valid),
        "pareto_size": len(pareto),
        "best_val_accuracy": float(best_accuracy),
        "best_feasible_val_accuracy": float(best_feasible) if best_feasible is not None else None,
        "latency_cap_ms": float(latency_cap),
        "size_cap_bytes": int(size_cap),
        "min_latency_ms": float(min(latencies)),
        "median_latency_ms": float(latency_cap),
        "max_latency_ms": float(max(latencies)),
        "min_size_bytes": int(min(sizes)),
        "median_size_bytes": int(size_cap),
        "max_size_bytes": int(max(sizes)),
        "epochs": args.epochs,
        "population": args.population if args.method == "nsga2" else None,
        "generations": args.generations if args.method == "nsga2" else None,
        "candidate_budget": args.candidates,
        "temperature": args.temperature,
        "alpha_override": args.alpha_override,
        "search_seconds": float(search_seconds),
        "search_minutes": float(search_seconds / 60.0),
    }


def save_results(
    output_dir: Path,
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    data,
    args: argparse.Namespace,
    valid_configs: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = [item for item in records if not item.get("failed") and item.get("metrics")]
    pareto = pareto_front(valid) if valid else []
    with (output_dir / "candidates.json").open("w") as handle:
        json.dump(records, handle, indent=2)
    with (output_dir / "pareto.json").open("w") as handle:
        json.dump(pareto, handle, indent=2)
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    with (output_dir / "search_space.json").open("w") as handle:
        json.dump(
            {
                "num_valid_configs": len(valid_configs),
                "configs": valid_configs,
            },
            handle,
            indent=2,
        )
    with (output_dir / "search_config.json").open("w") as handle:
        json.dump(vars(args), handle, indent=2)
    with (output_dir / "split_indices.json").open("w") as handle:
        json.dump(
            {
                "train": data.train_indices.tolist(),
                "val": data.val_indices.tolist(),
                "test": data.test_indices.tolist(),
            },
            handle,
        )


def run_random(
    valid_configs: list[dict[str, Any]],
    data,
    teacher: dict[str, Any],
    args: argparse.Namespace,
    min_params: int,
    max_params: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], float]:
    rng = random.Random(args.seed)
    count = min(args.candidates, len(valid_configs))
    configs = unique_random_configs(valid_configs, count, rng)
    records = []
    started = time.monotonic()
    for position, config in enumerate(configs, start=1):
        if args.max_minutes and (time.monotonic() - started) / 60.0 >= args.max_minutes:
            print(f"Budget stop after {position - 1} candidates", flush=True)
            break
        record = next(item for item in valid_configs if item["key"] == config.key())
        print(f"[random {position}/{count}] {config.key()}", flush=True)
        records.append(
            evaluate_candidate(record, data, teacher, args, min_params, max_params, device)
        )
    return records, time.monotonic() - started


def stratified_configs(
    valid_configs: list[dict[str, Any]], count: int
) -> list[StudentConfig]:
    """Space-filling initialization across the parameter range.

    A purely random initial population can miss the large regular models that
    define the accuracy extreme. Picking capacity quantiles guarantees that the
    cheap and expensive ends of the space are both represented.
    """
    ordered = sorted(valid_configs, key=lambda item: (item["params"], item["key"]))
    if count >= len(ordered):
        return [config_from_record(item) for item in ordered]
    if count == 1:
        return [config_from_record(ordered[-1])]
    indices = sorted(
        {
            round(position * (len(ordered) - 1) / (count - 1))
            for position in range(count)
        }
    )
    selected = [config_from_record(ordered[index]) for index in indices]
    if len(selected) < count:
        used = {config.key() for config in selected}
        for item in reversed(ordered):
            if item["key"] not in used:
                selected.append(config_from_record(item))
                used.add(item["key"])
            if len(selected) == count:
                break
    return selected


def run_nsga2(
    valid_configs: list[dict[str, Any]],
    data,
    teacher: dict[str, Any],
    args: argparse.Namespace,
    min_params: int,
    max_params: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], float]:
    rng = random.Random(args.seed)
    valid_by_key = {item["key"]: item for item in valid_configs}
    population_size = min(args.population, len(valid_configs))
    generations = max(1, args.generations)
    all_records: list[dict[str, Any]] = []
    started = time.monotonic()

    initial_configs = stratified_configs(valid_configs, population_size)
    population = []
    for position, config in enumerate(initial_configs, start=1):
        if args.max_minutes and (time.monotonic() - started) / 60.0 >= args.max_minutes:
            print("Budget stop during initialization", flush=True)
            return all_records, time.monotonic() - started
        print(f"[nsga2 init {position}/{population_size}] {config.key()}", flush=True)
        record = next(item for item in valid_configs if item["key"] == config.key())
        result = evaluate_candidate(record, data, teacher, args, min_params, max_params, device)
        all_records.append(result)
        population.append(
            {
                **make_individual(config, record),
                "metrics": result.get("metrics", {}),
                "failed": result.get("failed", False),
            }
        )
    assign_rank_crowding(population)

    for generation in range(2, generations + 1):
        if args.max_minutes and (time.monotonic() - started) / 60.0 >= args.max_minutes:
            print(f"Budget stop before generation {generation}", flush=True)
            break
        children = []
        used = {item["config_key"] for item in population}
        attempts = 0
        while len(children) < population_size and attempts < 500:
            attempts += 1
            parent_a = tournament(population, rng)
            parent_b = tournament(population, rng)
            child = crossover(
                config_from_record(parent_a["config"]),
                config_from_record(parent_b["config"]),
                rng,
            )
            if rng.random() < 0.8:
                child = mutate(child, valid_by_key, rng)
            if child.key() not in valid_by_key:
                continue
            if child.key() in used:
                child = mutate(child, valid_by_key, rng)
            if child.key() not in valid_by_key or child.key() in used:
                continue
            used.add(child.key())
            record = valid_by_key[child.key()]
            children.append((child, record))

        if len(children) < population_size:
            fallback = unique_random_configs(
                valid_configs, population_size - len(children), rng, used
            )
            for config in fallback:
                children.append((config, valid_by_key[config.key()]))

        evaluated_children = []
        for position, (config, record) in enumerate(children, start=1):
            if args.max_minutes and (time.monotonic() - started) / 60.0 >= args.max_minutes:
                print(f"Budget stop mid-generation {generation}", flush=True)
                break
            print(
                f"[nsga2 gen {generation} child {position}/{len(children)}] {config.key()}",
                flush=True,
            )
            result = evaluate_candidate(record, data, teacher, args, min_params, max_params, device)
            all_records.append(result)
            evaluated_children.append(
                {
                    **make_individual(config, record),
                    "metrics": result.get("metrics", {}),
                    "failed": result.get("failed", False),
                }
            )
        if not evaluated_children:
            break
        population = select_next(population + evaluated_children, population_size)
        assign_rank_crowding(population)
        best = max(
            (item.get("metrics", {}).get("val_accuracy", -1.0) for item in population),
            default=-1.0,
        )
        print(
            f"[nsga2] generation {generation}/{generations} done; "
            f"population best val={best:.4f}; total evals={len(all_records)}",
            flush=True,
        )
        if args.max_minutes and (time.monotonic() - started) / 60.0 >= args.max_minutes:
            break
    return all_records, time.monotonic() - started


def main() -> None:
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_configs = enumerate_valid_configs(args.dataset)
    print(f"Valid configs: {len(valid_configs)}", flush=True)
    if len(valid_configs) < 5:
        raise RuntimeError("Search space too small; check the capacity limits")
    min_params, max_params = capacity_bounds(valid_configs)
    print(f"Capacity bounds: {min_params:,} – {max_params:,} params", flush=True)

    data = build_cifar_data(
        args.dataset,
        args.data_root,
        batch_size=args.batch_size,
        workers=args.workers,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
    )
    print(
        f"Data: train={len(data.train_loader.dataset)} val={len(data.val_loader.dataset)} "
        f"test={len(data.test_loader.dataset)}",
        flush=True,
    )
    teacher = load_teacher_logits(args.dataset, args.teacher_root)
    assert_teacher_matches(data, teacher)
    print(
        f"Teacher logits: train={tuple(teacher['train_logits'].shape)} "
        f"test={tuple(teacher['test_logits'].shape)}",
        flush=True,
    )

    if args.method == "nsga2":
        records, search_seconds = run_nsga2(
            valid_configs, data, teacher, args, min_params, max_params, device
        )
    else:
        records, search_seconds = run_random(
            valid_configs, data, teacher, args, min_params, max_params, device
        )

    summary = summarize(records, args, search_seconds)
    save_results(output_dir, records, summary, data, args, valid_configs)
    print("SEARCH_SUMMARY " + json.dumps(summary), flush=True)
    if summary.get("pareto_size"):
        pareto = pareto_front([item for item in records if not item.get("failed") and item.get("metrics")])
        print("PARETO_FRONT", flush=True)
        for item in sorted(pareto, key=lambda entry: entry["metrics"]["val_accuracy"], reverse=True):
            metrics = item["metrics"]
            print(
                f"  acc={metrics['val_accuracy']:.4f} "
                f"lat={metrics['latency_ms']:.2f}ms size={metrics['size_bytes'] / 1024:.1f}KB "
                f"params={metrics['params']:,} flops={metrics['flops'] / 1e6:.1f}M "
                f"{item['config_key']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
