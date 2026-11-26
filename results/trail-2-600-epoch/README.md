# Trail 2 — 600-Epoch Student Experiments

**Scope:** the final 600-epoch attempt to give adaptive KD the same schedule as
the base paper. This trail answers one question: **does a longer schedule make
adaptive KD beat fixed KD?**

**Status:** complete for seed 1; seed 2 completed CE and fixed KD, adaptive seed 2
was stopped after it was clearly not separating. No checkpoint or ONNX file was
saved (the probe records metrics only).

---

## 1. Hypothesis

The base paper trains each searched student for **600 epochs**. Trail 1 used
200 epochs and found only a small, one-seed +0.43 gain for fixed KD. The
hypothesis was:

> With a 600-epoch schedule, the student has enough capacity/time to absorb the
> teacher’s soft targets, and a capacity-conditioned adaptive KD rule will beat
> fixed KD.

The adaptive rule tested was:

```
alpha(c) = clamp(0.98 - 0.28*c, 0.65, 1.0),  c = normalized parameter count
T = 10, no T² multiplier
```

For the 226K model, `c ≈ 0.781`, so **α ≈ 0.761** (more KD than the base paper’s
0.8). This is the “larger student gets more KD” direction suggested by Trail 1.

---

## 2. Setup

Same as Trail 1:

| Item | Value |
|---|---|
| Dataset | CIFAR-10 |
| Split | 45k train / 5k validation; 10k test held out |
| Teacher | ResNet-50, 96.95% standard / 97.08% TTA |
| Student | `d4 [24,48,96,192] k3 regular`, 226,258 params, 27.87 M FLOPs |
| Optimizer | SGD, momentum 0.9, Nesterov |
| LR | 0.05, cosine over 600 epochs |
| Weight decay | 5e-4 |
| Batch size | 128 |
| Augmentation | random crop + horizontal flip (no RandAugment/CutMix) |
| Loss | `alpha*CE + (1-alpha)*KL`, no T² |
| Hardware | Modal A100-40GB |
| Seeds | 1 (all variants); 2 (CE/fixed only) |

Variants:

- **CE:** α=1.0 (no KD)
- **Fixed KD:** α=0.8, T=10, no T² (base-paper setting)
- **Adaptive v2:** α=0.761, T=10, no T²

---

## 3. Results

### Seed 1 — all three variants

| Variant | Val | Test | Macro F1 | Train time |
|---|---:|---:|---:|---:|
| CE | 89.74% | 89.52% | 89.52% | 1732 s (28.9 min) |
| Fixed KD α=0.8 | **90.38%** | **89.75%** | **89.72%** | 1720 s (28.7 min) |
| Adaptive KD α=0.761 | 90.14% | 89.47% | 89.48% | 1701 s (28.4 min) |

### Seed 2 — CE and fixed KD

| Variant | Test |
|---|---:|
| CE | 89.58% |
| Fixed KD α=0.8 | 89.39% |
| Adaptive KD | stopped at epoch ~257/600; clearly behind |

### Two-seed comparison

| Variant | Seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|
| CE | 89.52% | 89.58% | **89.55%** |
| Fixed KD | 89.75% | 89.39% | **89.57%** |
| Adaptive KD | 89.47% | — | — |

**Verdict:** fixed KD is **+0.02 points** over CE across two seeds — a tie.
Adaptive KD is **−0.28** vs fixed KD on seed 1 and below CE. The 600-epoch
schedule did not produce a positive adaptive result.

---

## 4. What worked

- **Training stability at 600 epochs:** no divergence, no NaN, cosine schedule
  fine; all runs completed in ~28.5 minutes.
- **Fixed KD is neutral, not harmful:** 89.57% mean vs 89.55% CE. It does not
  damage the student.
- **Cost control:** ~**$1.20 per 600-epoch run**; five complete runs ≈ **$6**,
  inside the $10 budget.
- **Decision quality:** the experiment is decisive enough to stop the adaptive
  branch rather than spend more seeds on a <0.3-point effect.

## 5. What did not work

- **Adaptive KD:** α=0.761 is worse than fixed α=0.8 on seed 1; the direction
  “larger student gets more KD” is not supported.
- **Longer schedule alone:** CE at 600 epochs is **89.52%**, identical to CE at
  200 epochs (89.52%). The extra 400 epochs did not improve the simple CNN.
- **Fixed KD gain is not robust:** +0.23 on seed 1, −0.19 on seed 2; mean +0.02.
  The Trail 1 +0.43 at 200 epochs was one seed and did not replicate.
- **No checkpoint/ONNX:** the probe records metrics only, so this trail cannot
  feed the phone benchmark without a finalization rerun.

---

## 6. Why 600 epochs did not help

The bottleneck is not optimization time. It is the **student architecture and
training recipe**:

1. The 4-block plain CNN has no residual/dilated/depthwise cell; its capacity
   saturates around 89–90% on CIFAR-10 with crop/flip.
2. The base paper’s student is a searched cell with dilated convolution,
   depthwise-separable convolution, and pooling, trained with a stronger
   augmentation pipeline.
3. Our 600-epoch CE run uses crop/flip only; longer training cannot create the
   missing inductive bias.
4. KD can only transfer what the student can represent; with a plain 226K CNN,
   the teacher’s soft targets add little.

This is consistent with Trail 1: KD was neutral/negative at 104K, slightly
positive at 226K/200 (one seed), and neutral at 226K/600 (two seeds).

---

## 7. Comparison with the base paper

| Item | Base paper | Trail 2 (600 epochs) |
|---|---:|---:|
| Teacher | ResNet-50, 95.54% | ResNet-50, **96.95%** |
| Student params | 0.18 M | 0.226 M |
| Student FLOPs | 34.88 M | **27.87 M** |
| Student accuracy | **94.55%** | **89.75%** (fixed KD, seed 1) |
| Gap | — | **−4.80 points** |

The teacher is **1.41 points stronger** than the base paper’s teacher, yet the
student is 4.8 points lower. Teacher quality is not the bottleneck. The gap is
the student architecture and training recipe; 600 epochs alone does not close it.

At matched parameters/FLOPs the comparison is not yet fair:

- Our 226K model has **more parameters** than the base paper’s 0.18 M (226K vs
  180K) but **fewer FLOPs** (27.9 M vs 34.88 M). The base paper’s student is a
  different cell architecture with a different inductive bias.
- A matched-FLOPs comparison at ~35M and 0.18M is still required.

---

## 8. Scope and direction to beat the base paper

### What would count as “beating” it

At minimum, one of:

1. **≥94.55% CIFAR-10 at ≤0.18 M params and ≤34.88 M FLOPs.**
2. Same accuracy as the base paper at **lower latency/model size**.
3. A **better Pareto front** at a fixed search/training budget, with matched
   evaluation.

Trail 2 is 4.8 points short on (1). More KD or more epochs will not close that.

### A. Change the student architecture first

- Add **residual connections** (ResNet-style blocks) at 0.18–0.25 M params.
- Add **dilated convolution** and **depthwise-separable** operations; the base
  paper’s cell uses both.
- Add a small **SE** block only if the parameter budget allows.
- Keep the 30–35 M FLOPs target to match the base paper.

### B. Change the training recipe

- **RandAugment (2,9)**, **CutMix**, **random erasing 0.25**, **EMA 0.999**.
- 600 epochs, warmup + cosine, label smoothing 0.1.
- This is the teacher’s recipe; the student currently uses only crop/flip.
- Expect strong augmentation to slow epochs; budget ~$1.5–2 per 600-epoch model.

### C. KD

- Use **fixed α=0.8, T=10, no T²**; drop adaptive KD.
- Evaluate KD only after the architecture reaches ~92–93% CE; otherwise the
  effect is below seed noise.
- If KD still does not help, report the negative ablation and keep the search
  contribution.

### D. Search

- Use CE as the cheap proxy for 50 candidates; retrain finalists with fixed KD.
- Expand the space with residual/dilated cells; re-run the capacity audit.
- Report NSGA-II vs random as a **tie on best accuracy, Pareto-density win**,
  not as dominance.

### E. Evaluation

- ≥2 seeds for finalists; report mean ± std.
- Matched params/FLOPs vs the base paper.
- Phone latency: ONNX Runtime Web/WASM, batch 1, median/p95; label the runtime.
- Do not claim Raspberry Pi latency.

### F. Realistic scope

If the architecture/recipe change does not reach ~93–94%, the paper should be a
**reproducibility and negative-result study**:

- reproducible 128-config space,
- full NSGA-II + equal-budget random,
- measured Pareto front,
- fixed KD neutral, adaptive KD negative,
- phone latency/proxy calibration.

That is honest and useful, but it is not the “2–3 major improvements” the
professor asked for. The next experiment must be an architecture/recipe change,
not another KD weight sweep.

---

## 9. Artifacts and reproduction

Code: `src/experiments/student_search/`

Logs:

- `agent-workspace/student_search/adapt600_s1.log`
- `agent-workspace/student_search/adapt600_s2.log`

Command for seed 1:

```bash
.venv/bin/modal run src/experiments/student_search/modal_search.py \
  --mode probe --dataset cifar10 --epochs 600 --seed 1 \
  --output-name adapt600_s1 \
  --probe-variants ce,fixed,adaptive_v2_t10 \
  --probe-no-t2 \
  --probe-config-json '{"depth":4,"channels":[24,48,96,192],"kernel":3,"op":"regular","se":false}'
```

Seed 2 used the same command with `--seed 2 --output-name adapt600_s2`.

Volumes:

- `/teacher` → `cifar-resnet50-teacher`
- `/data` → `cifar-data-cache`
- `/checkpoints` → `cifar-student-search`

The probe does not save checkpoints. To get an ONNX model for the phone, run the
finalizer with `--epochs 600 --export-onnx --finalize-alpha-mode fixed
--finalize-no-t2`; estimated cost ~$1.3.

---

## 10. Claim boundary for Trail 2

Supported:

- 600-epoch training is stable and affordable (~$1.20/run).
- Fixed KD is neutral across two seeds (89.57% vs 89.55% CE).
- Adaptive KD α=0.761 is worse than fixed KD on seed 1 (89.47% vs 89.75%).
- 600 epochs alone does not improve the plain 226K CNN over 200 epochs.

Not supported:

- Adaptive KD improves over fixed KD.
- Longer training closes the gap to the base paper.
- Fixed KD gives a robust gain at 600 epochs.
- The current student can reach 94.55% with this recipe.
