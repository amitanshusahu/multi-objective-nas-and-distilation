# Student Search — Results So Far

**Status:** preliminary; final 300-epoch finalists are still training. All numbers
below are measured validation/test accuracy, not mock values. Search used the
official 45k/5k train/val split; the 10k test set was not touched until the final
stage.

## 1. Search space

128 valid configurations after capacity filtering:

- depth 1–4,
- channel patterns from `[24]` to `[32,64,128,256]`,
- kernel 3/5,
- regular or depthwise-separable convolution,
- optional SE.

Parameter range: **1,834–289,382**; CIFAR-10 cap 300k params / 100M FLOPs.
This covers the base paper’s 0.14–0.25 M regime.

## 2. Teacher

| Dataset | Standard | TTA | Params |
|---|---:|---:|---:|
| CIFAR-10 | 96.95% | 97.08% | 23.52 M |
| CIFAR-100 | 84.29% | 84.72% | 23.71 M |

Teacher logits are cached; the teacher never runs during student training.

## 3. CE-only search, 50 candidates per method

10 epochs per candidate, 10 population × 5 generations for NSGA-II; uniform
random sampling for the baseline.

| Method | Best val | Pareto points | Best feasible (own median caps) | Search time |
|---|---:|---:|---:|---:|
| NSGA-II | 83.78% | **24** | 71.22% | 33.5 min |
| Random | **83.80%** | 18 | 70.38% | 29.9 min |

**Honest reading:** best accuracy is a tie. NSGA-II produces a denser Pareto
front, but the feasible-point comparison depends on the cap. At a common cap
(latency 1.149 ms, size 92.4 KB), random’s best feasible is 73.2% and NSGA-II’s is
68.8%. Do **not** claim NSGA-II beats random on best accuracy at this budget.

Best architecture: `d4 [24,48,96,192] k3 regular` — 226,258 params, 27.9 M FLOPs,
896.7 KB. A 251k SE variant is 0.02 points better at 999 KB.

## 4. KD ablation

### Small model (104k params), 50 epochs, 2 seeds

| Variant | Test accuracy |
|---|---:|
| CE only | **84.99%** |
| Fixed KD, α=0.8, T=10, T² scaling | 84.88% |
| Adaptive KD, α=0.739, T=10 | 84.45% |
| Reversed KD, α=0.861, T=10 | 84.63% |

### Small model, 100 epochs, 1 seed

| Variant | Test accuracy |
|---|---:|
| CE | **86.19%** |
| α=0.90, T=4, T² scaling | 85.95% |
| Base-paper KD, α=0.8, T=10, no T² | 85.73% |

### Large model (226k params), 200 epochs, 1 seed

| Variant | Test accuracy |
|---|---:|
| CE | 89.52% |
| Base-paper KD, α=0.8, T=10, no T² | **89.95%** |
| Adaptive KD, α=0.845, T=10, no T² | stopped: clearly worse than fixed at matched epoch |

**Reading:** KD is neutral-to-negative for the 104k model at 50–100 epochs. It
becomes a small positive (+0.43) for the 226k model at 200 epochs. The
capacity-conditioned adaptive rule did not beat fixed α=0.8; the earlier
0.2–0.8 α range was far too aggressive. **Adaptive KD is not supported by these
experiments yet.** Fixed base-paper KD is the only KD setting with a positive
result.

## 5. Finalists

Selection: best accuracy, best ≤250k, and knee from the NSGA-II Pareto front.
Two unique configs were selected. Training: 300 epochs, strong augmentation
(RandAugment 2/9 + random erasing), base-paper KD (α=0.8, T=10, no T²), one seed,
ONNX export. Results will replace this section when the run completes.

## 6. Budget

Measured/estimated student-search spend so far: **~$12–14** of the remaining
$24 (teacher training already cost $6). The 300-epoch finalists add ~$2. The
plan remains under $20 for the student phase.

## 7. What this means for the paper

Supported so far:

- A reproducible, capacity-audited student space with explicit parameter/FLOP/size
  accounting.
- A complete NSGA-II implementation and an equal-budget random baseline.
- A measured Pareto front; NSGA-II gives more front points but not a higher best
  accuracy at 50 evaluations.
- A KD ablation that shows the fixed base-paper setting is near the useful
  boundary; aggressive KD hurts.

Not supported yet:

- “Adaptive KD improves over fixed KD.”
- “NSGA-II beats random search.”
- Beating the base paper’s 94.55% at 0.18 M parameters (our 226k/200-epoch model
  is 89.95%; the remaining gap is likely training length/augmentation, not the
  search).

The paper should either (a) obtain a positive adaptive-KD result at a larger
student/longer schedule, or (b) reframe the contribution around reproducible
multi-objective selection + phone-measured latency and report the KD result as a
negative ablation. Do not combine the two claims without evidence.
