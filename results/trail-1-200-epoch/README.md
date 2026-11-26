# Trail 1 — 200-Epoch Student Search Experiments

**Scope:** all experiments that used a 200-epoch (or shorter) student training
schedule. This is the trail that built the search pipeline, found the capacity
effect, and produced the first positive fixed-KD result.

**Status:** complete. The 200-epoch results are measured; the final 600-epoch
confirmation is in `../trail-2-600-epoch/README.md`.

---

## 1. Question

Can a compact student CNN, selected by a multi-objective search and trained with
teacher-guided KD, approach the base paper’s accuracy at a similar parameter
budget?

Base paper target (CIFAR-10, ResNet-50 teacher):

| Base paper | Value |
|---|---:|
| Teacher accuracy | 95.54% |
| Student parameters | 0.18 M |
| Student accuracy | **94.55%** |
| Student FLOPs | 34.88 M |

---

## 2. Setup

### Teacher

| Dataset | Standard | TTA | Params |
|---|---:|---:|---:|
| CIFAR-10 | 96.95% | 97.08% | 23.52 M |
| CIFAR-100 | 84.29% | 84.72% | 23.71 M |

Teacher logits are cached on the Modal volume:
`/teacher/<dataset>/<dataset>_a100/teacher_train_logits.pt` and
`teacher_test_logits.pt`. The teacher never runs during student training.

### Data

- Official CIFAR-10 train split (50k) → fixed **45k train / 5k validation**.
- Official 10k test set held out; used only for final reporting.
- Train transforms: random crop 32 (pad 4), horizontal flip, normalize.
- No strong augmentation in the search; no RandAugment/CutMix.

### Student space

128 valid configurations after capacity filtering:

- depth 1–4,
- channel patterns from `[24]` to `[32,64,128,256]`,
- kernel 3 or 5,
- regular or depthwise-separable convolution,
- optional SE.

Parameter range **1,834–289,382**; CIFAR-10 cap 300k params / 100M FLOPs.
This covers the base paper’s 0.14–0.25 M regime.

### Training

| Item | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, Nesterov |
| LR | 0.05, cosine |
| Weight decay | 5e-4 |
| Batch size | 128 |
| Epochs | 20 for search; 50–200 for ablations |
| Precision | AMP |
| Loss | `alpha * CE + (1-alpha) * T² * KL`, unless stated |
| Hardware | Modal A100-40GB |

### Search

- NSGA-II: population 10 × 5 generations = 50 evaluations.
- Random baseline: 50 uniform samples.
- Objectives: validation accuracy ↑, CPU latency proxy ↓, model size ↓.
- Stratified capacity initialization for NSGA-II after the first run exposed
  coverage bias.

---

## 3. Experiment A — first search with aggressive adaptive KD

**KD rule:** `alpha(c) = 0.2 + 0.6c`, T=4. Smaller students received much
stronger KD.

| Method | Best val | Pareto | Best feasible | Time |
|---|---:|---:|---:|---:|
| Random | **83.94%** | 22 | 69.10% | 29.7 min |
| NSGA-II | 78.46% | 18 | 70.26% | 32.5 min |

**Observation:** random found a **226K regular CNN** at 83.94%; NSGA-II never
evaluated that family. NSGA-II’s population collapsed onto depthwise models
because they are cheaper at 10 epochs. The problem was **initialization coverage
and the KD weight**, not the NSGA-II machinery.

**Fix:** stratified capacity initialization; test a narrower KD range.

---

## 4. Experiment B — clean CE search (50 candidates each)

`alpha=1.0`, T=10, 10 epochs.

| Method | Best val | Pareto | Best feasible* | Time |
|---|---:|---:|---:|---:|
| NSGA-II | 83.78% | **24** | **71.22%** | 33.5 min |
| Random | **83.80%** | 18 | 70.38% | 29.9 min |

\*Each method’s own median latency/size caps. At a common cap the feasible-point
comparison flips toward random; the result is cap-dependent.

**Observation:** best accuracy is a tie. NSGA-II produces a denser Pareto front.
Do **not** claim “NSGA-II beats random” at 50 evaluations.

Best architecture: `d4 [24,48,96,192] k3 regular` — **226,258 params**,
27.87 M FLOPs, 896.7 KB.

---

## 5. Experiment C — KD ablation on a 104K model

Architecture: `d3 [32,64,128] k3 regular`, **104,042 params**, 39.5 M FLOPs.

### 50 epochs, 2 seeds

| Variant | Test accuracy |
|---|---:|
| CE only | **84.995%** |
| Fixed KD α=0.8, T=10, T² scaling | 84.880% |
| Adaptive KD α=0.739, T=10, T² scaling | 84.445% |
| Reversed KD α=0.861, T=10, T² scaling | 84.625% |

### 100 epochs, 1 seed

| Variant | Test accuracy |
|---|---:|
| CE | **86.19%** |
| α=0.90, T=4, T² scaling | 85.95% |
| Base-paper KD α=0.8, T=10, no T² | 85.73% |

### 30-epoch α/T probe

| Variant | Test accuracy |
|---|---:|
| CE | 83.80% |
| α=0.90, T=4 | 83.85% |
| α=0.95, T=4 | 83.77% |
| α=0.90, T=10 | 83.57% |
| α=0.95, T=10 | 83.76% |

**Observation:** KD is neutral-to-negative for the 104K model at 50–100 epochs.
The capacity-conditioned rule that gives small students more KD is the wrong
direction. All α/T variants are within ~0.25 points.

---

## 6. Experiment D — 226K model, 200 epochs

Architecture: `d4 [24,48,96,192] k3 regular`, 226,258 params, 27.87 M FLOPs.
One seed.

| Variant | Val | Test |
|---|---:|---:|
| CE | 90.34% | 89.52% |
| Base-paper KD α=0.8, T=10, no T² | **90.44%** | **89.95%** |
| Adaptive KD α=0.845, T=10, no T² | stopped — clearly worse at matched epoch | — |

**Observation:** the first positive KD result: **+0.43 test** over CE. It only
appears when the student is larger (226K) and trained longer (200 epochs).
The adaptive rule (less KD for larger students) is worse than fixed α=0.8.

---

## 7. What worked

- Cached teacher logits; no teacher forward pass during student training.
- 128-config capacity-audited space; 226K regular CNN is the strongest family.
- CE-only search with 50 candidates produces a usable Pareto front.
- Fixed KD α=0.8, T=10, no T² at 226K/200 epochs: **89.95% test**, +0.43 over CE.
- Stratified capacity initialization prevents the large-regular family from being
  missed.
- Full NSGA-II loop, equal-budget random baseline, JSON logs, fixed split.

## 8. What did not work

- **Adaptive KD with the 0.2–0.8 range**; too much KD, severe underfitting.
- **Adaptive KD with 0.65–0.90**, even corrected; small students prefer little/no KD.
- **NSGA-II maximizing best accuracy** at 50 evaluations; it ties random.
- **KD on the 104K model** at 50–100 epochs; neutral to negative.
- The 200-epoch KD gain is **one seed**; it did not replicate at 600 epochs.

---

## 9. How it was achieved

Code: `src/experiments/student_search/`

| File | Role |
|---|---|
| `search_space.py` | 128 configs, model factory, param/FLOP/size profiling |
| `data.py` | 45k/5k split, teacher-logit indexing, CIFAR loaders |
| `kd.py` | CE + KD, optional T² |
| `nsga2.py` | non-dominated sort, crowding, tournament, replacement |
| `run_search.py` | candidate training, latency proxy, NSGA-II/random |
| `run_kd_ablation.py` | CE/fixed/adaptive/reversed ablation |
| `run_kd_probe.py` | α/T probes, 226K config support |
| `modal_search.py` | Modal A100 entry point and volumes |

Volumes:

- `/data` → `cifar-data-cache` (CIFAR-10/100 extracted)
- `/teacher` → `cifar-resnet50-teacher` (checkpoints + logits)
- `/checkpoints` → `cifar-student-search` (results)

Representative commands:

```bash
# CE search, NSGA-II
.venv/bin/modal run src/experiments/student_search/modal_search.py \
  --dataset cifar10 --method nsga2 --candidates 50 \
  --population 10 --generations 5 --epochs 10 \
  --output-name pilot_ce --max-minutes 120 --alpha-override 1.0

# CE search, random baseline
.venv/bin/modal run src/experiments/student_search/modal_search.py \
  --dataset cifar10 --method random --candidates 50 \
  --epochs 10 --output-name pilot_ce --max-minutes 120 --alpha-override 1.0

# 226K KD probe, 200 epochs
.venv/bin/modal run src/experiments/student_search/modal_search.py \
  --mode probe --dataset cifar10 --epochs 200 --seed 1 \
  --output-name probe226 --probe-variants ce,base --probe-no-t2 \
  --probe-config-json '{"depth":4,"channels":[24,48,96,192],"kernel":3,"op":"regular","se":false}'
```

Search cost: **~$2.63** for the 50 + 50 CE pair. KD probes added a few dollars.

---

## 10. Comparison with the base paper

| Item | Base paper | Trail 1 (200 epochs) |
|---|---:|---:|
| Teacher | ResNet-50, 95.54% | ResNet-50, **96.95%** |
| Student params | 0.18 M | 0.226 M |
| Student FLOPs | 34.88 M | **27.87 M** |
| Student accuracy | **94.55%** | **89.95%** (fixed KD) |
| Gap | — | **−4.60 points** |

The teacher is **1.41 points stronger** than the base paper’s teacher, yet the
student is 4.6 points lower. That rules out teacher quality as the main
bottleneck. The gap is the **student architecture and training recipe**:

- simple 4-block CNN with no residual/dilated cell,
- crop/flip only, no RandAugment/CutMix/EMA,
- 200 epochs vs the base paper’s 600,
- 45k train images vs 50k (5k validation).

---

## 11. Scope and direction to beat the base paper

To beat 94.55% at ≤0.18 M params and ≤34.88 M FLOPs, the next experiments must
change the student, not just the KD weight.

### A. Architecture (highest priority)

1. Add **residual connections** to each block; train the same 226K/0.18M budget.
2. Add **dilated convolution** and **depthwise-separable** operations to the
   student cell; the base paper’s search space uses both.
3. Add a small **SE** block only where it pays for itself; 251K SE was +0.02 at
   10 epochs, not enough.
4. Keep the capacity audit: 0.18–0.25 M params, 30–35 M FLOPs.

### B. Training recipe

1. **RandAugment (2,9) + CutMix + random erasing 0.25**, as used for the teacher.
2. **EMA** of student weights.
3. 600 epochs, warmup + cosine; label smoothing 0.1.
4. Keep 45k/5k; do not tune on test.

### C. KD

1. Use **fixed α=0.8, T=10, no T²**; do not use capacity-conditioned α.
2. Evaluate KD only after the architecture/recipe is strong enough to reach
   ~92–93% CE; otherwise the KD effect is within seed noise.
3. If KD still does not help, report it as a negative result and keep the
   multi-objective contribution.

### D. Search

1. Use CE as the cheap search proxy, then retrain finalists with fixed KD.
2. Keep 50 candidates if the budget is tight; expand to 100+ only if the
   architecture/recipe gap is closed.
3. Report NSGA-II vs random as a tie on best accuracy and a Pareto-density win,
   not as a dominance claim.

### E. Evaluation

- Compare at **matched params and FLOPs**, not just accuracy.
- Report phone latency (ONNX Runtime Web/WASM, batch 1, median/p95), not Pi.
- Use ≥2 seeds for finalists; one-seed gains are not claims.

**Minimum bar to beat the base paper:** ≥94.55% CIFAR-10 at ≤0.18 M parameters
and ≤34.88 M FLOPs, or the same accuracy at lower latency/size. Trail 1 is
**4.6 points short**; more KD alone will not close that.

---

## 12. Claim boundary for Trail 1

Supported:

- Reproducible 128-config space and full NSGA-II.
- 226K regular CNN is the strongest student family found.
- Fixed KD at 226K/200 epochs gives +0.43 (one seed).
- CE search at 50 evaluations gives a usable Pareto front; NSGA-II ties random on
  best accuracy but gives more front points.

Not supported:

- Adaptive KD improves over fixed KD.
- NSGA-II beats random on best accuracy.
- The base paper’s 94.55% is reachable with this simple student/recipe.
