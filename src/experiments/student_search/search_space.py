"""Student CNN search space, model factory, and analytical cost profiling."""

from __future__ import annotations

import io
import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Channel patterns per depth. They cover roughly 0.02–0.6 M params depending on
# kernel/op/SE, so the space can reach the base paper's 0.14–0.25 M regime.
CHANNEL_PATTERNS: dict[int, list[list[int]]] = {
    1: [[24], [32], [40], [48], [64]],
    2: [[16, 32], [24, 48], [32, 64], [40, 80], [48, 96], [64, 128]],
    3: [[16, 32, 64], [24, 48, 96], [32, 64, 128], [40, 80, 160], [48, 96, 192]],
    4: [[16, 32, 64, 128], [24, 48, 96, 192], [32, 64, 128, 256]],
}
KERNELS = [3, 5]
OPS = ["regular", "dw"]
SE_OPTIONS = [False, True]

DATASET_LIMITS = {
    "cifar10": {"max_params": 300_000, "max_flops": 100_000_000},
    "cifar100": {"max_params": 600_000, "max_flops": 180_000_000},
}


@dataclass(frozen=True)
class StudentConfig:
    depth: int
    channels: tuple[int, ...]
    kernel: int
    op: str
    se: bool

    def key(self) -> str:
        return json.dumps(
            {
                "depth": self.depth,
                "channels": list(self.channels),
                "kernel": self.kernel,
                "op": self.op,
                "se": self.se,
            },
            sort_keys=True,
        )


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = F.relu(self.fc1(scale), inplace=True)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class StudentCNN(nn.Module):
    def __init__(self, config: StudentConfig, num_classes: int = 10):
        super().__init__()
        padding = config.kernel // 2
        stem_channels = config.channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, config.kernel, padding=padding, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        blocks: list[nn.Module] = []
        in_channels = stem_channels
        for out_channels in config.channels:
            if config.op == "regular":
                block: list[nn.Module] = [
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        config.kernel,
                        padding=padding,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            else:
                block = [
                    nn.Conv2d(
                        in_channels,
                        in_channels,
                        config.kernel,
                        padding=padding,
                        groups=in_channels,
                        bias=False,
                    ),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            if config.se:
                block.append(SEBlock(out_channels))
            block.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*block))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.stem(x)))


def build_model(config: StudentConfig, num_classes: int) -> StudentCNN:
    if config.depth != len(config.channels):
        raise ValueError("depth must equal len(channels)")
    if config.kernel not in KERNELS or config.op not in OPS:
        raise ValueError("invalid kernel or op")
    return StudentCNN(config, num_classes=num_classes)


def count_macs(model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 32, 32)) -> int:
    """Count conv + linear MACs with forward hooks; BN/ReLU/pooling are omitted."""
    macs = 0
    hooks = []

    def conv_hook(module: nn.Conv2d, _inputs, output):
        nonlocal macs
        out_h, out_w = output.shape[-2], output.shape[-1]
        kernel = module.kernel_size[0] * module.kernel_size[1]
        macs += (
            out_h
            * out_w
            * module.in_channels
            * module.out_channels
            * kernel
            // module.groups
        )

    def linear_hook(module: nn.Linear, _inputs, _output):
        nonlocal macs
        macs += module.in_features * module.out_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_shape))
    model.train(was_training)
    for hook in hooks:
        hook.remove()
    return int(macs)


def model_size_bytes(model: nn.Module) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return int(buffer.tell())


def profile_config(config: StudentConfig, num_classes: int) -> dict[str, Any]:
    model = build_model(config, num_classes)
    params = sum(parameter.numel() for parameter in model.parameters())
    macs = count_macs(model)
    return {
        "params": int(params),
        "macs": int(macs),
        "flops": int(2 * macs),
        "size_bytes": model_size_bytes(model),
    }


def enumerate_valid_configs(dataset: str) -> list[dict[str, Any]]:
    num_classes = 10 if dataset == "cifar10" else 100
    limits = DATASET_LIMITS[dataset]
    valid: list[dict[str, Any]] = []
    for depth, patterns in CHANNEL_PATTERNS.items():
        for pattern in patterns:
            for kernel in KERNELS:
                for op in OPS:
                    for se in SE_OPTIONS:
                        config = StudentConfig(depth, tuple(pattern), kernel, op, se)
                        try:
                            profile = profile_config(config, num_classes)
                        except Exception:  # noqa: BLE001
                            continue
                        if profile["params"] > limits["max_params"]:
                            continue
                        if profile["flops"] > limits["max_flops"]:
                            continue
                        valid.append({**asdict(config), **profile, "key": config.key()})
    # Deduplicate by key, then sort by params for reproducible sampling.
    unique = {item["key"]: item for item in valid}
    return sorted(unique.values(), key=lambda item: (item["params"], item["key"]))


def config_from_record(record: dict[str, Any]) -> StudentConfig:
    return StudentConfig(
        depth=int(record["depth"]),
        channels=tuple(int(c) for c in record["channels"]),
        kernel=int(record["kernel"]),
        op=str(record["op"]),
        se=bool(record["se"]),
    )


def capacity_bounds(valid_configs: list[dict[str, Any]]) -> tuple[int, int]:
    params = [item["params"] for item in valid_configs]
    return min(params), max(params)


def adaptive_alpha(params: int, min_params: int, max_params: int) -> float:
    """CE weight as a modest function of capacity.

    The base paper uses alpha=0.8 at T=10. We keep that as the centre and move
    only +/-0.15: smaller students get slightly more KD (alpha down to 0.65),
    larger students slightly less (alpha up to 0.90). The earlier 0.2-0.8 range
    was far too aggressive and made KD dominate the loss.
    """
    if max_params <= min_params:
        return 0.8
    c = (params - min_params) / (max_params - min_params)
    c = min(1.0, max(0.0, c))
    return 0.65 + 0.25 * c


def adaptive_alpha_v2(params: int, min_params: int, max_params: int) -> float:
    """Capacity-conditioned CE weight fitted to the observed KD behavior.

    The 104k student prefers little/no KD (alpha near 0.9-1.0), while the 226k
    student benefits from more KD (alpha near 0.75). This rule therefore gives
    *larger* students more distillation, the opposite direction of the first
    rule. Clamped to [0.65, 1.0].
    """
    if max_params <= min_params:
        return 0.8
    c = (params - min_params) / (max_params - min_params)
    c = min(1.0, max(0.0, c))
    return max(0.65, min(1.0, 0.98 - 0.28 * c))


def crossover(parent_a: StudentConfig, parent_b: StudentConfig, rng: random.Random) -> StudentConfig:
    depth = parent_a.depth if rng.random() < 0.5 else parent_b.depth
    channels = parent_a.channels if rng.random() < 0.5 else parent_b.channels
    if len(channels) != depth:
        channels = parent_a.channels if len(parent_a.channels) == depth else parent_b.channels
    return StudentConfig(
        depth=depth,
        channels=tuple(channels),
        kernel=parent_a.kernel if rng.random() < 0.5 else parent_b.kernel,
        op=parent_a.op if rng.random() < 0.5 else parent_b.op,
        se=parent_a.se if rng.random() < 0.5 else parent_b.se,
    )


def mutate(
    config: StudentConfig,
    valid_by_key: dict[str, dict[str, Any]],
    rng: random.Random,
    attempts: int = 30,
) -> StudentConfig:
    for _ in range(attempts):
        candidate = config
        field = rng.choice(["depth", "kernel", "op", "se"])
        if field == "depth":
            depth = rng.choice(list(CHANNEL_PATTERNS))
            pattern = rng.choice(CHANNEL_PATTERNS[depth])
            candidate = StudentConfig(depth, tuple(pattern), config.kernel, config.op, config.se)
        elif field == "kernel":
            candidate = StudentConfig(config.depth, config.channels, rng.choice(KERNELS), config.op, config.se)
        elif field == "op":
            candidate = StudentConfig(config.depth, config.channels, config.kernel, rng.choice(OPS), config.se)
        else:
            candidate = StudentConfig(config.depth, config.channels, config.kernel, config.op, not config.se)
        if candidate.key() in valid_by_key:
            return candidate
    return config


def random_config(valid_configs: list[dict[str, Any]], rng: random.Random) -> StudentConfig:
    return config_from_record(rng.choice(valid_configs))
