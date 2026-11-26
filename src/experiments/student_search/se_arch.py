"""SE-inverted residual student for Trail 3.

Block: MobileNetV2-style expand -> depthwise -> SE -> project, with identity
residual when stride=1 and in/out channels match.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        scale = torch.nn.functional.relu(self.fc1(scale), inplace=True)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class SEInvertedResidual(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
        expand_ratio: int = 4,
        use_se: bool = True,
        dilation: int = 1,
    ):
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        hidden = int(round(in_channels * expand_ratio))
        padding = dilation * (kernel_size // 2)

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, hidden, 1, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.ReLU6(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    hidden,
                    hidden,
                    kernel_size,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=hidden,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ]
        )
        if use_se:
            layers.append(SqueezeExcitation(hidden, reduction=4))
        layers.extend(
            [
                nn.Conv2d(hidden, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return x + out if self.use_residual else out


@dataclass(frozen=True)
class SEConfig:
    channels: tuple[int, int, int, int]
    depths: tuple[int, int, int, int]
    kernels: tuple[int, int, int, int]
    expands: tuple[int, int, int, int]
    use_se: bool = True
    dilations: tuple[int, int, int, int] = (1, 1, 1, 1)

    def key(self) -> str:
        return (
            f"se_d{'-'.join(map(str, self.depths))}_"
            f"c{'-'.join(map(str, self.channels))}_"
            f"k{'-'.join(map(str, self.kernels))}_"
            f"e{'-'.join(map(str, self.expands))}_"
            f"se{int(self.use_se)}_"
            f"dil{'-'.join(map(str, self.dilations))}"
        )


class SEStudentCNN(nn.Module):
    def __init__(self, config: SEConfig, num_classes: int = 10, dropout: float = 0.1):
        super().__init__()
        self.config = config
        if len(config.channels) != 4 or len(config.depths) != 4:
            raise ValueError("expected four stages")
        stem_channels = config.channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU6(inplace=True),
        )

        stages: list[nn.Module] = []
        in_channels = stem_channels
        for stage in range(4):
            out_channels = config.channels[stage]
            stage_stride = 2 if stage in (1, 2) else 1
            for depth in range(config.depths[stage]):
                stride = stage_stride if depth == 0 else 1
                stages.append(
                    SEInvertedResidual(
                        in_channels,
                        out_channels,
                        stride=stride,
                        kernel_size=config.kernels[stage],
                        expand_ratio=config.expands[stage],
                        use_se=config.use_se,
                        dilation=config.dilations[stage],
                    )
                )
                in_channels = out_channels
        self.body = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_channels, num_classes)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)
        # zero-init the last BN gamma only for true residual blocks. A
        # non-residual block (stride/channel change) has no identity path;
        # zeroing its last BN would zero the whole stage output.
        for module in self.body.modules():
            if isinstance(module, SEInvertedResidual):
                last_bn = module.conv[-1]
                if isinstance(last_bn, nn.BatchNorm2d):
                    if module.use_residual:
                        nn.init.zeros_(last_bn.weight)
                    else:
                        nn.init.ones_(last_bn.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.body(self.stem(x)))
        return self.classifier(self.dropout(torch.flatten(x, 1)))


def count_macs(model: nn.Module, input_shape=(1, 3, 32, 32)) -> int:
    macs = 0
    hooks = []

    def conv_hook(module: nn.Conv2d, _inp, output):
        nonlocal macs
        h, w = output.shape[-2], output.shape[-1]
        macs += (
            h
            * w
            * module.in_channels
            * module.out_channels
            * module.kernel_size[0]
            * module.kernel_size[1]
            // module.groups
        )

    def linear_hook(module: nn.Linear, _inp, _out):
        nonlocal macs
        macs += module.in_features * module.out_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(*input_shape, device=device))
    model.train(was_training)
    for hook in hooks:
        hook.remove()
    return int(macs)


def profile_model(model: nn.Module, num_classes: int = 10) -> dict:
    params = sum(parameter.numel() for parameter in model.parameters())
    macs = count_macs(model)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return {
        "params": int(params),
        "macs": int(macs),
        "flops": int(2 * macs),
        "size_bytes": int(buffer.tell()),
    }


# Calibrated for the base-paper regime: ~0.181 M params.
TRAIL3_CONFIG = SEConfig(
    channels=(24, 36, 72, 112),
    depths=(1, 2, 1, 1),
    kernels=(3, 3, 5, 5),
    expands=(4, 4, 4, 4),
    use_se=True,
    dilations=(1, 1, 1, 1),
)
