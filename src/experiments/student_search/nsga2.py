"""Small, dependency-free NSGA-II primitives for the student search."""

from __future__ import annotations

import math
import random
from typing import Any

OBJECTIVES = [
    ("val_accuracy", "max"),
    ("latency_ms", "min"),
    ("size_bytes", "min"),
]


def _value(individual: dict[str, Any], key: str, direction: str) -> float:
    value = individual.get("metrics", {}).get(key)
    if value is None or not math.isfinite(float(value)):
        return -math.inf if direction == "max" else math.inf
    return float(value)


def dominates(first: dict[str, Any], second: dict[str, Any]) -> bool:
    no_worse = True
    strictly_better = False
    for key, direction in OBJECTIVES:
        a = _value(first, key, direction)
        b = _value(second, key, direction)
        if direction == "max":
            if a < b:
                no_worse = False
                break
            if a > b:
                strictly_better = True
        else:
            if a > b:
                no_worse = False
                break
            if a < b:
                strictly_better = True
    return no_worse and strictly_better


def fast_non_dominated_sort(individuals: list[dict[str, Any]]) -> list[list[int]]:
    count = len(individuals)
    dominated_by: list[list[int]] = [[] for _ in range(count)]
    domination_count = [0] * count
    first_front: list[int] = []

    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            if dominates(individuals[i], individuals[j]):
                dominated_by[i].append(j)
            elif dominates(individuals[j], individuals[i]):
                domination_count[i] += 1
        if domination_count[i] == 0:
            first_front.append(i)

    fronts: list[list[int]] = []
    current = first_front
    while current:
        fronts.append(current)
        next_front: list[int] = []
        for i in current:
            for j in dominated_by[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        current = next_front
    return fronts


def crowding_distance(front: list[int], individuals: list[dict[str, Any]]) -> dict[int, float]:
    distance = {index: 0.0 for index in front}
    if len(front) <= 2:
        return {index: math.inf for index in front}

    for key, direction in OBJECTIVES:
        ordered = sorted(front, key=lambda index: _value(individuals[index], key, direction))
        distance[ordered[0]] = math.inf
        distance[ordered[-1]] = math.inf
        low = _value(individuals[ordered[0]], key, direction)
        high = _value(individuals[ordered[-1]], key, direction)
        if not math.isfinite(low) or not math.isfinite(high) or high == low:
            continue
        span = high - low
        for position in range(1, len(ordered) - 1):
            index = ordered[position]
            if math.isinf(distance[index]):
                continue
            before = _value(individuals[ordered[position - 1]], key, direction)
            after = _value(individuals[ordered[position + 1]], key, direction)
            distance[index] += (after - before) / span
    return distance


def assign_rank_crowding(individuals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fronts = fast_non_dominated_sort(individuals)
    for rank, front in enumerate(fronts):
        distances = crowding_distance(front, individuals)
        for index in front:
            individuals[index]["rank"] = rank
            individuals[index]["crowding"] = distances[index]
    return individuals


def tournament(population: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    a, b = rng.sample(population, 2)
    rank_a = a.get("rank", 10**9)
    rank_b = b.get("rank", 10**9)
    if rank_a != rank_b:
        return a if rank_a < rank_b else b
    crowd_a = a.get("crowding", 0.0)
    crowd_b = b.get("crowding", 0.0)
    return a if crowd_a >= crowd_b else b


def select_next(combined: list[dict[str, Any]], population_size: int) -> list[dict[str, Any]]:
    assign_rank_crowding(combined)
    combined.sort(key=lambda item: (item.get("rank", 10**9), -item.get("crowding", 0.0)))
    return combined[:population_size]


def pareto_front(individuals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not individuals:
        return []
    fronts = fast_non_dominated_sort(individuals)
    return [individuals[index] for index in fronts[0]] if fronts else []
