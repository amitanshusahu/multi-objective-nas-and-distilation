# Plan to Beat the Base Paper — Architecture + Teacher Recipe + Multi-Objective Search

**Goal:** ≥94.55% CIFAR-10 at ≤0.18 M params and ≤34.88 M MACs (69.76 M FLOPs),
and a multi-objective Pareto front that includes that point.

**Current best:** 226K plain CNN, 27.87 M FLOPs, **89.52–89.95%**.  
**Gap:** ~4.6–5.0 points.  
**Diagnosis:** the bottleneck is the student block/training recipe, not KD weight
or search size.

---

## 1. What we already have (do not throw away)

### Teacher recipe — `results/teacher-training/recipe.md`

| Component | Setting |
|---|---|
| Model | ResNet-50 CIFAR stem: 3×3 s1 conv, no maxpool, 10/100-class head |
| Teacher accuracy | **96.95%** CIFAR-10, **84.29%** CIFAR-100 |
| Optimizer | SGD, momentum 0.9, Nesterov, wd 5e-4 |
| LR | 0.1, 5-epoch linear warmup, cosine to zero |
| Epochs | 200 CIFAR-10 / 250 CIFAR-100 |
| Batch | 128, AMP, grad clip 5.0 |
| Augmentation | RandomCrop 32/pad4, hflip, **RandAugment 2/9**, **CutMix α=1.0**, **RandomErasing 0.25** |
| Loss | label smoothing 0.1, soft-target CE |
| EMA | 0.999, evaluate EMA separately, checkpoint best EMA |
| TTA | hflip: +0.13 / +0.43 |
| Logits | cached fp16 train/test; teacher never runs during student training |

### Teammate block — `results/architecture-notes/README.md`

- MobileNetV2-style **SE-inverted residual**:
  expand 1×1 → BN → ReLU6 → depthwise k×k → BN → ReLU6 → SE → project 1×1 → BN
  → residual if stride 1 and in=out.
- Four stages; stem 3×3 s1; stage strides 1/2/2/1.
- 0.114M params / 41.88M FLOPs; **90.83% CE / 92.59% KD** at 80 epochs with a
  93.43% teacher.
- This block is better than our plain CNN at the same scale.

### Our search pipeline

- 128-config space, NSGA-II + random, 50 candidates, validation-only selection,
  test held out.
- Complete Parquet/JSON logging, latency proxy, Pareto utilities.
- We can reuse the NSGA-II code; replace the model factory and space.

---

## 2. The single most important bug to fix: KD target mismatch

Our current KD uses **cached teacher logits for clean images**, while the student
is trained with random crop/flip only. The teacher recipe uses **RandAugment +
CutMix + random erasing**. If we turn on strong augmentation but keep cached clean
logits, the teacher targets no longer correspond to the student’s input. KD will
be noisy and can look neutral or harmful.

Two valid protocols:

### Protocol A — teacher sees the same augmented batch (correct, expensive)

```python
for images, labels in loader:
    images = augment(images)
    with torch.no_grad():
        t_logits = teacher(images)
    s_logits = student(images)
    loss = alpha * CE(s_logits, labels) + (1-alpha) * T² * KL(s_logits, t_logits)
```

This is what the teammate does. It is correct under strong augmentation. It costs
a teacher forward per batch; at 0.18M student and 600 epochs, the teacher is ~23M,
so budget for ~20–30% extra time.

### Protocol B — clean KD branch + augmented CE branch

```python
s_aug = student(augment(images))
loss_ce = CE(s_aug, labels)
s_clean = student(images)
loss_kd = KL(s_clean, cached_teacher_logits)
loss = alpha * loss_ce + (1-alpha) * T² * loss_kd
```

This uses cached logits correctly but doubles the student forward. It is cheaper
than a teacher forward only if the student is much smaller than the teacher; at
0.18M vs 23M, Protocol A is probably cheaper and simpler.

**Do not** use cached clean logits with strong augmentations and call it KD. That
is a silent mismatch.

---

## 3. Target student architecture

Use the teammate block with the following changes.

### 3.1 Block

```
in_c -> expand 1×1 (hidden = in_c * e) -> BN -> ReLU6
     -> depthwise k×k, stride s -> BN -> ReLU6
     -> SE(hidden, reduction=4)
     -> project 1×1 -> BN
     -> + x if s=1 and in_c=out_c
```

- `zero_init_residual=True` on the last BN gamma.
- Dropout 0.1–0.2 before the classifier.
- ReLU6, not ReLU; it pairs with the inverted residual.

### 3.2 Stage layout

| Stage | Stride | Channels | Depth |
|---|---:|---:|---:|
| Stem | 1 | 24–32 | 1 conv |
| Stage 0 | 1 | 24–32 | 1–2 |
| Stage 1 | 2 | 36–48 | 1–2 |
| Stage 2 | 2 | 64–80 | 1–2 |
| Stage 3 | 1 | 96–128 | 1–2 |

This keeps 8×8 resolution at stage 3; do not downsample to 4×4 unless the
parameter/FLOPs budget demands it.

### 3.3 Add dilated depthwise in stage 3

Base paper’s space includes dilated convolution. Add a parallel branch in stage 3:

```
depthwise 3×3 dilation=1 -> BN -> ReLU6
depthwise 3×3 dilation=2 -> BN -> ReLU6
add/concat -> 1×1 fuse -> BN
```

This adds context at low parameter cost. Keep it optional; profile it.

### 3.4 Capacity calibration

Target **0.15–0.18 M params, 30–35 M MACs**. Do not trust the teammate’s
0.114M/0.18M “match.” Use the profiler:

```python
params = sum(p.numel() for p in model.parameters())
macs = count_macs(model)          # 1 MAC = 1 multiply-accumulate
flops = 2 * macs                  # report both
```

Build a small family, not one model:

| Variant | Params | Role |
|---|---:|---|
| S | 0.09–0.11M | low-cost Pareto point |
| M | 0.15–0.18M | **base-paper match** |
| L | 0.22–0.28M | accuracy upper bound |

Profile every candidate; reject >0.22M or >40M MACs for the matched comparison.

---

## 4. Training recipe for the student

Use the teacher recipe, with student-specific changes.

| Component | Setting |
|---|---|
| Epochs | **600** (base paper uses 600; our 200/600 plain CNN plateaued at 89.5) |
| Optimizer | SGD, momentum 0.9, Nesterov |
| LR | 0.1, 5-epoch warmup, cosine to zero |
| Weight decay | 5e-4 |
| Batch | 128 |
| Precision | AMP |
| Grad clip | 5.0 |
| Label smoothing | 0.1 |
| Augmentation | RandomCrop 32/pad4, hflip, **RandAugment 2/9**, **CutMix α=1.0**, **RandomErasing 0.25** |
| EMA | 0.999; evaluate EMA each epoch; save best EMA |
| TTA | hflip at final test; report standard and TTA separately |
| Dropout | 0.1–0.2 before classifier |

Why each matters:

- **RandAugment + CutMix + RandomErasing**: the teacher recipe’s main source of
  generalization; our student currently has none of it.
- **EMA**: removes late-epoch noise; the teacher’s best checkpoint is EMA.
- **600 epochs**: base paper schedule; the block is small, so this is affordable.
- **Label smoothing**: keeps soft targets informative; matches teacher training.
- **Warmup + clip**: prevents the dead-ReLU/10% trap the teammate documented.

---

## 5. KD protocol variants

Test these on the **same architecture** and same seed budget:

| ID | Loss | T | α / KD weight | Notes |
|---|---|---|---:|---|
| K0 | CE only | — | — | baseline |
| K1 | CE + KD, base paper | 10 | α=0.8 CE / 0.2 KD, no T² | reproduce base |
| K2 | CE + KD, standard | 4 | α=0.9 CE / 0.1 KD, T² | sharper |
| K3 | Dynamic, teammate | 3.0→1.8 | KD 0.70→0.30, T² | his schedule |
| K4 | Capacity-conditioned | 10 | α(c)=0.65–0.90, no T² | our failed rule; keep as negative control |
| K5 | Teacher choice | 10 | α=0.8 | ResNet-18 94.98 vs ResNet-50 96.95 |

Rules:

- **2–3 seeds** for K1/K3/K0; one seed for screening only.
- Teacher logits must match the student input (Protocol A or B above).
- Evaluate **validation** for selection; test once at the end.
- Report mean ± std; a 0.2-point difference is not a claim.

Expected: K3 or K1 gives the best result; K4 is a negative control. If K3 does not
beat K1 by ≥0.3 with 2 seeds, drop the dynamic schedule and use fixed KD.

---

## 6. Multi-objective design

Do not repeat the teammate’s 40-evaluation/3.36M-genome search.

### 6.1 Space

A calibrated space of **100–300 valid genomes**:

- block: SE-inverted residual, optional dilated branch, optional pooling branch;
- channels per stage: 2–3 choices around the calibrated widths;
- depths: 1–3;
- kernel: 3/5;
- expand: 2–4;
- SE: on/off;
- constraint: 0.10M ≤ params ≤ 0.25M; MACs ≤ 40M.

This is large enough to be a search, small enough for 100–200 evaluations.

### 6.2 Objectives

Use four **non-duplicate** objectives:

1. validation error (min),
2. measured CPU/phone latency (min),
3. params (min),
4. MACs (min).

Params and MACs are correlated; report that honestly. Do not call them
“orthogonal.” Energy is `not_measured` unless a meter exists.

### 6.3 Search budget

- Population 20 × 8 generations = 160 evaluations, or
- 100 random + 100 NSGA-II at equal budget.
- Proxy: 10–20 epochs with the same augmentation/KD protocol as final (not 3).
- 1 seed for screening; 2 seeds for top-5 finalists.
- Keep the test set untouched.

### 6.4 Selection

- Pareto front; report all points.
- Select a **knee** and a **matched-capacity point** (0.15–0.18M, ≤35M MACs).
- Compare against the base paper point at 0.18M/34.88M MACs.
- A model **dominates** the base point if accuracy ≥94.55 at ≤0.18M and
  ≤34.88M MACs, or if it has equal accuracy at lower cost.

---

## 7. Experiment matrix

| ID | Experiment | Budget | Success criterion |
|---|---|---|---|
| A1 | Architecture screen: S/M/L block, 100 epochs CE | 3 × ~8 min | M reaches ≥91% CE |
| A2 | 600-epoch CE on M | ~25 min | ≥93% CE |
| A3 | K0/K1/K3 on M, 2 seeds, 600 epochs | 6 × 25 min | best KD ≥ CE + 0.5 |
| A4 | Dilated branch vs none on M | 2 × 25 min | helps at matched MACs |
| A5 | Teacher choice: ResNet-18 vs ResNet-50 | 2 × 25 min | which transfers better |
| A6 | Pareto search: 100–160 candidates, 10–20 epoch proxy | ~2–3 h | front includes ≥94.5 at ≤0.18M |
| A7 | Top-3 retrain 600 epochs, 2 seeds, TTA | 6 × 25 min | mean ≥94.55 |
| A8 | Phone latency/ONNX for top-3 | ~15 min | median/p95 |

A100 cost at ~$2.50/h: 25 min ≈ **$1.04/run**.  
A3 (6 runs) ≈ **$6.2**; A7 (6 runs) ≈ **$6.2**; A6 proxy ≈ **$3–5**.  
A full campaign is ~**$15–18**. With the current ~$3.5 credit, prioritize A1/A2
and one A3 run first; do not launch the full matrix.

---

## 8. What would count as “outstanding”

1. **Matched-capacity win:** ≥94.55% at ≤0.18M params and ≤34.88M MACs.
2. **Pareto win:** a front point with higher accuracy at the same or lower MACs
   than the base paper; or equal accuracy at lower latency/size.
3. **Robustness:** 2–3 seeds, TTA reported separately, test once.
4. **Multi-objective evidence:** NSGA-II vs random at equal budget; no claim
   without the baseline.
5. **Deployment evidence:** phone CPU/ONNX latency, not T4; energy `not_measured`.

A realistic target for the first 0.18M SE-inverted-residual run is **93–94.5%**.
Whether it clears 94.55 depends on the block width, 600-epoch recipe, and KD
protocol. The teammate’s 0.114M/80-epoch result suggests the block is good enough
to try; it is not proof that 0.18M will clear the bar.

---

## 9. What not to do

- Do not run more plain-CNN configs; the ceiling is the block.
- Do not use 3-epoch proxies to select the final architecture.
- Do not use 40 evaluations in a 3.36M genome space and call it NAS.
- Do not use cached clean teacher logits with strong augmentation.
- Do not compare T4 GPU latency to Pi/Jetson.
- Do not report `latency × 7.5 W` as energy.
- Do not claim adaptive KD without fixed-KD and multi-seed baselines.
- Do not compare MACs to FLOPs.

---

## 10. Bottom line

The winning combination is:

> **Teammate’s SE-inverted residual block, widened to 0.18M, trained with the
> teacher’s 600-epoch RandAugment/CutMix/EMA recipe, distilled with teacher
> logits computed on the same augmented inputs, and selected by a calibrated
> multi-objective Pareto search with a phone latency measurement.**

That is the shortest credible path to 94.5%+. More search space or more KD
weights on the old plain CNN will not get there.
