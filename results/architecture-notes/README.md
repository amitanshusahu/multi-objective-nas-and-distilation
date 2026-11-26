# Architecture Notes — Teammate’s SE-Inverted Residual Student

Source: `sourav3571/minor` root files (`Trial1.py`, `Trial2.py`, `Trial3.py`, README1–3).
These notes extract the reusable architecture, not the search claims.

---

## 1. The block

`Trial3.py` uses a MobileNetV2-style inverted residual with Squeeze-and-Excitation:

```python
class SEInvertedResidual(nn.Module):
    def __init__(self, in_c, out_c, stride=1, kernel_size=3,
                 expand_ratio=3, use_se=True):
        hidden = round(in_c * expand_ratio)
        layers = []
        if expand_ratio != 1:
            layers += [Conv2d(in_c, hidden, 1, bias=False),
                       BatchNorm2d(hidden), ReLU6(inplace=True)]
        layers += [Conv2d(hidden, hidden, kernel_size, stride=stride,
                          padding=kernel_size // 2, groups=hidden, bias=False),
                   BatchNorm2d(hidden), ReLU6(inplace=True)]
        if use_se:
            layers.append(SqueezeExcitation(hidden, reduction=4))
        layers += [Conv2d(hidden, out_c, 1, bias=False),
                   BatchNorm2d(out_c)]
        self.conv = nn.Sequential(*layers)
        self.use_residual = (stride == 1 and in_c == out_c)

    def forward(self, x):
        return x + self.conv(x) if self.use_residual else self.conv(x)
```

SE block:

```python
AdaptiveAvgPool2d(1)
Conv2d(c, max(4, c // 4), 1) -> ReLU
Conv2d(max(4, c // 4), c, 1) -> Sigmoid
x * scale
```

### Why it is stronger than our plain CNN

- **Residual connections** make optimization easier at the same parameter count.
- **Depthwise convolution** gives spatial mixing at low cost.
- **Expansion + projection** gives a wider nonlinearity per parameter.
- **SE** re-weights channels; cheap, and useful when width is small.
- The 1×1 expand/project structure is parameter-efficient; the 0.114 M model reaches
  90.83% CE in 80 epochs, versus our 226K plain CNN at 89.5% in 200–600 epochs.

This is the single most valuable piece of the teammate’s work.

---

## 2. Stage layout

`Trial3.py` uses four stages:

| Stage | Output channels | Stride | Depth |
|---|---:|---:|---:|
| Stem | `c0` | 1 | 1 conv |
| Stage 0 | `c0` | 1 | `d0` blocks |
| Stage 1 | `c1` | 2 | `d1` blocks |
| Stage 2 | `c2` | 2 | `d2` blocks |
| Stage 3 | `c3` | 1 or 2 | `d3` blocks |
| Head | `c3` | — | global pool + dropout + linear |

For 32×32 CIFAR:

```
32×32 -> 32×32 (stage0) -> 16×16 (stage1) -> 8×8 (stage2) -> 8×8 (stage3)
```

This keeps more spatial resolution than a standard ImageNet stem, which matters on
CIFAR.

---

## 3. Genome / search vectors

Teammate’s `Trial3.py`:

```python
channels = [[24, 28], [36, 48], [64, 80], [96, 128]]
depths   = [1, 2, 3]
kernels  = [3, 5]
expands  = [2, 3, 4]
use_se   = [True, False]
```

One genome chooses one value per stage for channels, depths, kernels, expands,
plus a global SE flag. The space is:

```
2^4 × 3^4 × 2^4 × 3^4 × 2 = 3,359,232 genomes
```

Trial 3 evaluates only **40** of them (10 population × 3 generations). That is
**0.0012% coverage**; this is not a credible NAS search, but the block is still
useful.

---

## 4. Capacity calibration

Teammate’s selected model: **0.114 M params**, 41.88 M FLOPs (his convention),
90.83% CE / 92.59% KD at 80 epochs.

The base paper’s target is **0.18 M params / 34.88 M MACs** (69.76 M FLOPs).
To match, the student must be widened/deepened, not just copied.

Starting points to profile (verify with `compute_model_metrics`; parameter counts
depend on BN/SE details):

| Channels | Depths | Kernel | Expand | Approx params |
|---|---|---|---:|---:|
| `[24,36,64,96]` | `[2,2,2,2]` | 3 | 2 | ~150k |
| `[24,48,64,128]` | `[1,1,2,1]` | 3 | 3 | ~151k |
| `[24,36,64,96]` | `[2,1,1,1]` | 5 | 4 | ~150k |
| `[24,40,64,96]` | `[2,2,3,2]` | 5 | 4 | ~465k |
| `[32,48,80,128]` | `[1,2,2,2]` | 5 | 4 | ~621k |

The last two are too large; use them only as upper-bound checks. The 0.15–0.22M
regime needs shallow stages and/or narrower channels. Do **not** trust the
teammate’s “0.114M matches 0.18M” claim; it does not.

---

## 5. Recommended block for our project

Use the teammate’s block as the base, with three changes:

### 5.1 Residual + zero-init

Keep the identity residual. Zero-initialize the last BN gamma in each block
(`zero_init_residual`) so each block starts as identity.

### 5.2 Add a dilated depthwise branch in the last stage

The base paper’s search space includes dilated convolution. Add a parallel
depthwise branch in stage 3 only:

```
depthwise 3×3, dilation=1 -> BN -> ReLU6
depthwise 3×3, dilation=2 -> BN -> ReLU6
concat or add -> 1×1 fuse -> BN
```

This adds context without a large parameter cost. Profile it; keep stage 3 at
`c3` 96–128 and depth 1–2.

### 5.3 Optional pooling branch

The base paper also searches pooling. Add a `MaxPool2d(3, stride=1, padding=1)`
identity branch as an optional genome value; it costs zero parameters and gives
the search a cheap regularization option. Use it only if it survives the proxy.

### 5.4 Candidate family

Instead of one architecture, build a small family by width/depth scaling:

| Variant | Target | Purpose |
|---|---|---|
| S | 0.09–0.11M | Pareto low-cost point |
| M | 0.15–0.18M | **base-paper match** |
| L | 0.22–0.28M | accuracy upper bound |

This gives a controlled Pareto front without relying on a 40-evaluation NAS.

---

## 6. What not to copy

- The 3.36M-genome search with 40 evaluations.
- The 3-epoch proxy as a final architecture selector.
- The “4 orthogonal objectives” claim; params/FLOPs/latency are correlated.
- T4 GPU latency presented as edge latency.
- `latency × 7.5 W` energy with a T4 measurement.
- The claim that 0.114M matches 0.18M.
- The FLOPs-vs-MACs table; fix units before comparing.

---

## 7. One-paragraph summary

The teammate’s real contribution is a **parameter-efficient SE-inverted residual
student** that reaches 90.8% CE / 92.6% KD at 0.114M/80 epochs with a weak 93.4%
teacher. That is a better block than our plain CNN. The search around it is not
credible (40 evaluations in 3.36M genomes, 3-epoch proxy, no random baseline), and
the table mixes MACs/FLOPs and T4 latency with edge claims. Use the block, widen
it to 0.18M, train it with the teacher recipe and a correct KD protocol, and use a
small calibrated multi-objective search for the Pareto front.
