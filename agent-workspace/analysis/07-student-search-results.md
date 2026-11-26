# Student Search — Updated Status (through 600-epoch experiment)

**Last updated:** 2026-11-27
**Status:** search pipeline complete; 200-epoch and 600-epoch experiments complete;
adaptive KD is a negative result. No experiments are currently running.

This is the master status file. The detailed, standalone write-ups are:

- [`results/trail-1-200-epoch/README.md`](../../results/trail-1-200-epoch/README.md)
- [`results/trail-2-600-epoch/README.md`](../../results/trail-2-600-epoch/README.md)

---

## 1. What is complete

| Component | Status |
|---|---|
| Teacher artifacts | Done: CIFAR-10 ResNet-50 96.95%, CIFAR-100 84.29% |
| Cached teacher logits | Done; teacher never runs during student training |
| Student search space | Done: 128 valid configs, 1,834–289,382 params, capacity-audited |
| Student model factory + profiling | Done: params, FLOPs, size, CPU latency |
| KD loss | Done: CE + KD, optional T², base-paper no-T² mode |
| NSGA-II | Done: init, tournament, crossover, mutation, non-dominated sort, crowding, elitist replacement |
| Random baseline | Done: equal 50-candidate budget |
| 200-epoch experiments | Done |
| 600-epoch experiments | Done for seed 1; seed 2 CE/fixed done, adaptive stopped |
| Final ONNX/phone benchmark | **Not done**; no checkpoint was saved by the 600-epoch probe |

---

## 2. Search results — 50 candidates per method, CE, 10 epochs

| Method | Best val | Pareto points | Best feasible* | Time |
|---|---:|---:|---:|---:|
| NSGA-II | 83.78% | **24** | **71.22%** | 33.5 min |
| Random | **83.80%** | 18 | 70.38% | 29.9 min |

\*Each method’s own median latency/size caps. At a common cap the feasible-point
comparison flips toward random; the result is cap-dependent.

**Reading:** best accuracy is a tie. NSGA-II gives a denser Pareto front, not a
higher maximum. Do not claim “NSGA-II beats random.”

Best architecture: `d4 [24,48,96,192] k3 regular` — **226,258 params**,
**27.87 M FLOPs**, 896.7 KB.

---

## 3. KD ablation — 104K model

### 50 epochs, 2 seeds

| Variant | Test accuracy |
|---|---:|
| CE only | **84.995%** |
| Fixed KD α=0.8, T=10, with T² | 84.880% |
| Adaptive KD α=0.739, T=10 | 84.445% |
| Reversed KD α=0.861, T=10 | 84.625% |

### 100 epochs, 1 seed

| Variant | Test accuracy |
|---|---:|
| CE | **86.19%** |
| α=0.90, T=4, with T² | 85.95% |
| Base-paper KD α=0.8, T=10, no T² | 85.73% |

### 30-epoch α/T probe

| Variant | Test accuracy |
|---|---:|
| CE | 83.80% |
| α=0.90, T=4 | 83.85% |
| α=0.95, T=4 | 83.77% |
| α=0.90, T=10 | 83.57% |
| α=0.95, T=10 | 83.76% |

**Reading:** KD is neutral-to-negative for the 104K model at 50–100 epochs.
More KD (adaptive or fixed) does not help a capacity-limited student.

---

## 4. 226K model — 200 epochs

| Variant | Val | Test |
|---|---:|---:|
| CE | 90.34% | 89.52% |
| Base-paper KD α=0.8, T=10, no T² | **90.44%** | **89.95%** |
| Adaptive KD α=0.845, T=10, no T² | stopped — worse at matched epoch | — |

**Reading:** the only positive KD result, **+0.43** over CE, at 226K/200 epochs.
It is one seed and did not replicate at 600 epochs.

---

## 5. 226K model — 600 epochs

| Variant | Seed 1 val | Seed 1 test | Seed 2 test |
|---|---:|---:|---:|
| CE | 89.74% | 89.52% | 89.58% |
| Fixed KD α=0.8, T=10, no T² | **90.38%** | **89.75%** | 89.39% |
| Adaptive KD α=0.761, T=10, no T² | 90.14% | 89.47% | stopped |

**Two-seed means:** CE **89.55%**, fixed KD **89.57%** — a tie.

**Reading:**
- Fixed KD’s seed-1 +0.23 did not replicate (seed 2 was −0.19); the mean gain is
  **+0.02**.
- Adaptive KD is **−0.28** vs fixed on seed 1 and below CE.
- 600 epochs did not improve CE over 200 epochs (89.52% both).
- Adaptive seed 2 was stopped after epoch ~257/600.

**Conclusion: adaptive KD is not supported. Fixed KD is neutral at 600 epochs.**

---

## 5b. Trail 3 — 0.18 M SE-inverted residual, cached KD (stopped early)

A single 0.18 M SE-inverted-residual model (`channels=(24,36,72,112)`, depths
`(1,2,1,1)`, 180,946 params, 18.86 M MACs) was trained for 140/600 epochs with
cached teacher logits + crop/flip and fixed KD α=0.8/T=10/no T².

| Metric | Value |
|---|---:|
| Best raw val | 81.60% |
| Best EMA val | 80.34% (epoch 134) |
| Last train CE | ~0.925 |
| Last KD KL | ~0.0054 |

The run was stopped because validation plateaued around 80–82% and could not
reach 93%. The cached-logit/weak-aug path is not sufficient for this block.
A zero-init bug in non-residual blocks was found and fixed during the run.
No final test metrics exist. See
`../results/trail-3-se-inverted-residual/README.md`.

## 6. Comparison with the base paper

| Item | Base paper | Trail 1 (200) | Trail 2 (600) |
|---|---:|---:|---:|
| Teacher | ResNet-50, 95.54% | ResNet-50, **96.95%** | ResNet-50, **96.95%** |
| Student params | 0.18 M | 0.226 M | 0.226 M |
| Student FLOPs | 34.88 M | **27.87 M** | **27.87 M** |
| Student accuracy | **94.55%** | 89.95% | 89.75% (seed 1) |
| Gap | — | **−4.60** | **−4.80** |

Our teacher is **1.41 points stronger** than the base paper’s teacher, yet the
student is ~4.7 points lower. Teacher quality is not the bottleneck. The gap is
the **student architecture and training recipe**:

- plain 4-block CNN, no residual/dilated/depthwise cell;
- crop/flip only, no RandAugment/CutMix/EMA;
- 45k train images vs 50k (5k validation);
- base uses 600 epochs and a searched cell.

At matched parameters/FLOPs, our 226K model has **more parameters** than the base
0.18 M (226K vs 180K) but **fewer FLOPs** (27.87 M vs 34.88 M). A matched-FLOPs
comparison at ~35 M is still required.

---

## 7. What works

- Cached teacher logits and a teacher-free student loop.
- Capacity-audited 128-config space; 226K regular CNN is the strongest family.
- Complete NSGA-II and equal-budget random baseline.
- CE search produces a usable Pareto front in ~30 minutes.
- Fixed KD is safe (neutral at 600; small one-seed gain at 200).
- 600-epoch training is stable and cheap (~$1.20/run).

## 8. What does not work

- Adaptive KD: both the original 0.2–0.8 range and the corrected 0.65–0.90 /
  0.761 rules.
- KD on the 104K student at 50–100 epochs.
- NSGA-II beating random on best accuracy at 50 evaluations.
- Longer training alone; 600 epochs did not improve CE over 200.
- Reaching the base paper’s 94.55% with this simple student/recipe.

---

## 9. Budget

Approximate student-phase spend: **~$14–16** including search, ablations, and the
600-epoch runs. Teacher training was **$6**. The 600-epoch experiment used five
complete runs at ~$1.20 each (~$6). Remaining credit is roughly **$3–4**; check
Modal billing for the exact figure.

No Modal apps are running.

---

## 10. Claim boundary

Supported:

- Reproducible 128-config student space and complete NSGA-II.
- NSGA-II gives more Pareto points than random at equal budget.
- 226K regular CNN reaches 89.5–89.95% test with fixed KD.
- Fixed KD is neutral at 600 epochs across two seeds.
- Adaptive KD is worse than fixed KD in every completed comparison.

Not supported:

- “Adaptive KD improves over fixed KD.”
- “NSGA-II beats random on best accuracy.”
- “600 epochs closes the gap to the base paper.”
- “The current student reaches 94.55% at 0.18 M / 34.88 M.”

---

## 11. Direction to beat the base paper

The next experiment must change the student, not the KD weight.

### Architecture

1. Add residual connections to each block.
2. Add dilated convolution and depthwise-separable operations; the base paper’s
   cell uses both.
3. Add a small SE block only where it pays for itself.
4. Keep 0.18–0.25 M params and 30–35 M FLOPs.

### Training

1. RandAugment 2/9, CutMix, random erasing 0.25, EMA 0.999.
2. 600 epochs, warmup + cosine, label smoothing 0.1.
3. Keep the 45k/5k split; test set untouched.

### KD

1. Fixed α=0.8, T=10, no T²; drop adaptive KD.
2. Evaluate KD only after CE reaches ~92–93%; otherwise the effect is below seed
   noise.

### Search

1. Use CE as the cheap proxy; retrain finalists with fixed KD.
2. Expand the space with residual/dilated cells; re-run the capacity audit.
3. Report NSGA-II vs random as a tie on best accuracy and a Pareto-density win.

### Evaluation

1. ≥2 seeds for finalists; report mean ± std.
2. Matched params/FLOPs vs the base paper.
3. Phone latency via ONNX Runtime Web/WASM, batch 1, median/p95; label the runtime.

**Minimum bar to beat the base paper:** ≥94.55% CIFAR-10 at ≤0.18 M params and
≤34.88 M FLOPs, or the same accuracy at lower latency/size. The current student
is **4.6–4.8 points short**; more KD or more epochs will not close that.

If the architecture/recipe change fails, the paper should be framed as a
reproducible multi-objective benchmark with honest negative KD results, not as an
adaptive-KD improvement.
