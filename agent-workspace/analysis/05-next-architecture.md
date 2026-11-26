# Next Architecture: From Trained Teachers to Student Search

**Status:** Teacher stage is done (reported: ResNet-50 CIFAR-10 96+, CIFAR-100 84+).
**Next stage:** student architecture search, adaptive KD, multi-objective selection, edge validation, ablations, paper.

This report supersedes the generic loop in `03-architecture-review.md`. It assumes the teacher exists and its logits can be cached, so the teacher is no longer inside the search loop.

---

## 1. What changes now

| Before | After |
|---|---|
| Teacher training was an open task | Teacher is frozen; only its logits are used |
| Teacher inference could happen every batch | Logits are cached once; candidate training indexes them |
| Search was a conceptual loop | Search is a concrete NSGA-II loop with a fixed candidate budget |
| "Adaptive KD" was a formula sketch | Adaptive KD is a candidate-training policy with a fixed-architecture ablation |
| Board was drawn inside the loop | Board is outside the inner loop; top-k calibration only |
| Four objectives were assumed | Three measured objectives + optional energy, or four only if a meter exists |
| Final selection was `max(accuracy)` | Constrained/knee selection with multiple operating points |

---

## 2. The architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 0. TEACHER ARTIFACTS (DONE — FREEZE BEFORE STUDENT WORK)                     │
│                                                                              │
│  ResNet-50 CIFAR-10 (96+)          ResNet-50 CIFAR-100 (84+)                 │
│         │                                  │                                 │
│         └──────────────┬───────────────────┘                                 │
│                        v                                                     │
│  teacher_test_metrics.json   teacher_{train,test}_logits.pt                  │
│  class order, mean/std, checkpoint hash, standard vs TTA accuracy            │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 │ cached soft targets (no teacher in the loop)
                                 v
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. STUDENT SEARCH SPACE                                                      │
│                                                                              │
│  config = { depth d ∈ {1..4}, channels [c1..cd] ∈ {16..256},                 │
│             kernel k ∈ {3,5}, op ∈ {regular, depthwise-separable}, SE? }     │
│                                                                              │
│  validity gate: shapes, channel monotonicity, param/FLOP cap                 │
│  capacity audit: cover ~0.05–0.30 M params and ~10–50 M FLOPs                │
│  (current max [16,32,64] k5 is only ~66 K / 15.6 M — too small)              │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 │
                                 v
┌──────────────────────────────────────────────────────────────────────────────┐
│ 2. INNER LOOP — NSGA-II (search budget B candidate trainings)                │
│                                                                              │
│   population init ──► validity gate ──► train from scratch                   │
│        ^                                      │                              │
│        │                                      │  CE + adaptive KD            │
│        │                                      │  alpha(c), T                 │
│        │                                      v                              │
│        │                          validation accuracy                       │
│        │                          params, FLOPs, size                        │
│        │                          proxy latency (batch 1, median/p95)        │
│        │                                      │                              │
│        │                                      v                              │
│        │                          non-dominated sort                        │
│        │                          crowding distance                         │
│        │                                      │                              │
│        └──── tournament / crossover / mutation / elitist replacement ◄───────┘
│                                                                              │
│   Pareto archive (validation only)                                           │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 │ top-k (k ≈ 5)
                                 v
┌──────────────────────────────────────────────────────────────────────────────┐
│ 3. OUTER LOOP — FINALIZATION AND EDGE VALIDATION                             │
│                                                                              │
│   top-k retrain (full budget, 3 seeds)                                       │
│        │                                                                     │
│        v                                                                     │
│   ONNX export + numerical check                                              │
│        │                                                                     │
│        v                                                                     │
│   board latency: median/p95, batch 1, warm-up, thermal state                 │
│   energy: J/request only if a meter/instrument exists                       │
│        │                                                                     │
│        v                                                                     │
│   proxy-to-board calibration / re-rank (one feedback iteration)              │
│        │                                                                     │
│        v                                                                     │
│   constrained / knee selection ──► final test once ──► mean ± std, P/R/F1    │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 │
                                 v
┌──────────────────────────────────────────────────────────────────────────────┐
│ 4. EVIDENCE / ABLATIONS                                                      │
│                                                                              │
│  E1  CE vs fixed KD vs adaptive KD vs reversed KD  (fixed architecture)      │
│  E2  random search vs NSGA-II                      (equal budget)            │
│  E3  accuracy-only vs Pareto/constrained selection (same candidate pool)     │
│  E4  proxy latency vs board latency                (rank correlation)        │
│  E5  base-paper comparison at matched params/FLOPs                           │
│  E6  search cost, failures, negative results                                 │
└──────────────────────────────────────────────────────────────────────────────┘
```

### The two loops in one line

- **Inner loop:** train candidates with adaptive KD; rank by validation accuracy + proxy cost; evolve.
- **Outer loop:** retrain top-k, export, measure on the board, calibrate the proxy, select, test once.

The board is **not** in the inner loop. Measuring every candidate on a Pi/Jetson is infeasible; it would dominate search time and make the evolutionary loop meaningless.

---

## 3. Component contracts

### 3.1 Teacher artifacts

Before any student run, freeze:

```
teacher/
├── teacher_test_metrics.json        # standard + TTA accuracy, macro P/R/F1, confusion matrix
├── teacher_train_logits.pt          # 50k × classes, fp16
├── teacher_test_logits.pt           # 10k × classes, fp16
├── teacher_meta.json                # dataset, classes, mean/std, checkpoint hash, params, FLOPs
└── teacher_eval.py                  # reproducible evaluation command
```

Rules:
- Teacher accuracy must be on the **official test set**, not a validation split carved from the training set.
- Report **standard and TTA** separately; do not mix them.
- Verify class order and normalization match the student data pipeline.
- If CIFAR-100 is 84+, record whether that is standard or TTA; both are useful, but they are different rows.

### 3.2 Student search space

Start from the base-paper regime, not the tiny mock space:

| Item | Values |
|---|---|
| Depth | 1–4 blocks |
| Channels | per-block, e.g. `[32,64,128]`, `[48,96,192]`, `[64,128,256]` |
| Kernel | 3, 5 |
| Operation | regular conv, depthwise-separable conv |
| Optional | SE block, width multiplier |
| Validity | output spatial size ≥ 1, channels monotonic, params/FLOPs within cap |

Audit every legal config analytically (conv + BN + linear, 32×32 input, FLOPs = 2×MACs) and report the min/max. The space must reach ~0.18 M params / ~35 M FLOPs to compare with the base paper's best CIFAR-10 student.

### 3.3 Adaptive KD policy

```
q = parameter_count(config)          # or FLOPs; not depth × width²
c = (q - q_min) / (q_max - q_min)    # normalized over the legal space
alpha = 0.2 + 0.6 * c                # CE weight; KD weight = 1 - alpha
loss = alpha * CE + (1 - alpha) * T² * KL(teacher || student)
```

- Tune `T` on validation over a small grid (e.g. 2, 4, 8); never on test.
- Log `q`, `c`, `alpha`, `T`, CE, KL, and KD weight per candidate/epoch.
- The fixed-architecture ablation is the key evidence: CE vs fixed KD (alpha=0.5) vs adaptive vs reversed. Hold architecture, data, seed, epochs, optimizer, and T fixed.
- If adaptive does not beat fixed KD, report that; a clean negative result is still a contribution.

### 3.4 NSGA-II

Use `pymoo` or implement:

1. Population initialization (legal, no duplicates).
2. Candidate evaluation (train from scratch, fixed budget).
3. Fast non-dominated sort.
4. Crowding distance.
5. Binary tournament on (rank, crowding).
6. Uniform/SBX crossover.
7. Mutation (one or more fields; keep legal).
8. Elitist (μ+λ) replacement.
9. Fixed generation/evaluation budget.
10. Equal-budget random-search baseline.

Objectives:
- Maximize validation accuracy.
- Minimize latency (proxy in the inner loop; board in the outer loop).
- Minimize model size (state_dict bytes).
- Parameters/FLOPs as constraints or secondary objectives.
- Energy only if measured; otherwise `not_measured`.

### 3.5 Selection

Do not select `max(accuracy)` from the Pareto archive. Predeclare one:

- **Constraint:** latency ≤ L, size ≤ S, params ≤ P; choose the most accurate feasible model.
- **Knee:** best marginal accuracy per unit cost.
- **Device profile:** weights/constraints for a named application.
- **Multiple operating points:** report 3–5 models across the front.

If no candidate is feasible, report that; do not relax the constraints after seeing test results.

### 3.6 Measurement

| Metric | Inner loop | Outer loop |
|---|---|---|
| Validation accuracy | Yes | Yes (final candidates) |
| Params/FLOPs | Yes | Yes |
| Size (state_dict bytes) | Yes | Yes |
| Latency | Proxy (desktop/GPU, batch 1, median/p95) | Board (ONNX Runtime, batch 1, median/p95) |
| RAM | Optional | Board if available |
| Energy | No | Only with a meter; else `not_measured` |

---

## 4. Experiment matrix and budget

| ID | Question | Comparison | Budget | Primary metric |
|---|---|---|---|---|
| E0 | Teacher quality | CIFAR-10 vs CIFAR-100, standard vs TTA | Done | Test accuracy, macro F1 |
| E1 | Does KD help? | CE vs fixed KD vs adaptive vs reversed, fixed arch | 4 × 3 seeds × 100 epochs | Val accuracy, macro F1 |
| E2 | Does adaptive KD change the front? | Fixed KD vs adaptive vs reversed, full search | 3 policies × 1–2 seeds × 80 candidates × 30 epochs | Hypervolume, best feasible accuracy |
| E3 | Does NSGA-II beat random? | NSGA-II vs random, equal candidate budget | 2 methods × 2 seeds × 80 candidates × 30 epochs | Hypervolume, IGD, feasible rate |
| E4 | Does Pareto selection beat accuracy-only? | Same candidate pool, two selection rules | Reuse E3 records | Feasible accuracy at latency/size cap |
| E5 | Base-paper comparison | Best student at ~0.18 M / ~35 M FLOPs vs 94.55% | Top-5 retrain, 3 seeds | Accuracy gap |
| E6 | Board vs proxy | Top-3 ONNX, board latency; rank correlation | 1–3 seeds | Spearman rho, selected model |
| E7 | Search cost | Teacher, candidate, measurement, wall time | All runs | GPU-hours, candidate count |

**Minimum credible paper:** E0 + E1 + E3 + E4 + E5 + E7 + one board measurement (E6). E2 is needed if the adaptive-KD claim is a main contribution.

**Budget estimate on A100 (rough):**

- E1: 24 runs × 2–3 min ≈ 1–1.5 h.
- E2/E3: 320 candidate trainings × 1–2 min ≈ 5–10 h.
- E5: 30 retrains × 5–8 min ≈ 2.5–4 h.
- Total ≈ 9–15 GPU-hours, roughly $25–40 at A100 rates.
- Do a pilot first (16 population × 5 generations, one seed, CIFAR-10), then scale.

---

## 5. Actionable steps, in order

### Phase 0 — Freeze the teacher (before any student run)

1. Evaluate both teachers on the **official test set**; save standard and TTA accuracy separately.
2. Save `teacher_train_logits.pt` and `teacher_test_logits.pt` with labels, classes, mean/std, dataset, and checkpoint hash.
3. Write `teacher_meta.json` with params, FLOPs, checkpoint path/hash, and the exact eval command.
4. **Gate:** logits shape `(50000, C)` and `(10000, C)`, class order matches, teacher test accuracy reproduced. If not, stop.

### Phase 1 — Student model factory and capacity audit

1. Implement `StudentCNN(config)` with depth, per-block channels, kernel, and op.
2. Add `count_params`, `count_flops` (conv + BN + linear; 32×32 input; state the convention).
3. Add a validity gate (shape, channel monotonicity, param/FLOP cap) and a failure reason.
4. Audit every legal config; produce a table of min/max params and FLOPs.
5. **Gate:** the space covers at least ~0.05–0.30 M params and ~10–50 M FLOPs. If not, widen it before searching.

### Phase 2 — KD module and fixed-architecture ablation

1. Implement `kd_loss(student_logits, teacher_logits, labels, T, alpha)` with cached logits.
2. Train one fixed architecture under:
   - CE only,
   - fixed KD (`alpha=0.5`),
   - capacity-adaptive KD,
   - reversed adaptive KD.
3. Use 3 seeds, same data/epochs/optimizer, `T` tuned on validation.
4. **Gate:** adaptive KD is not worse than fixed KD on average; if it is, diagnose teacher quality, T, alpha range, or capacity proxy before searching.

### Phase 3 — Full NSGA-II and equal-budget baseline

1. Implement or integrate `pymoo`; unit-test dominance, crowding, ties, constraints.
2. Log every candidate with the result schema below.
3. Implement random search with the same candidate count, epochs, data, and seeds.
4. **Gate:** one pilot search writes a complete Pareto archive and a random baseline; no candidate is silently dropped.

Result schema:

```json
{
  "run_id": "...", "seed": 1, "dataset": "cifar10",
  "config": {"depth": 3, "channels": [48, 96, 192], "kernel": 3, "op": "regular"},
  "alpha_ce": 0.42, "kd_weight": 0.58, "temperature": 4.0,
  "epochs": 30, "val_accuracy": 0.0, "val_loss": 0.0,
  "params": 0, "flops": 0, "size_bytes": 0,
  "latency_median_ms": 0.0, "latency_p95_ms": 0.0,
  "ram_mb": null, "energy_j": null,
  "feasible": true, "failure_reason": null
}
```

### Phase 4 — Pilot search, then full search

1. Pilot: 16 population × 5 generations, 20–30 epochs, CIFAR-10, one seed.
2. Check epoch time, candidate failures, Pareto front, and output size.
3. Full: 80–120 candidates per method, 2 seeds; random baseline at the same budget.
4. **Gate:** NSGA-II hypervolume is better than random by a predeclared margin; if not, report the negative result or check the budget/objectives.

### Phase 5 — Finalization and edge measurement

1. Take top-5 candidates; retrain with 150–200 epochs and 3 seeds.
2. Export ONNX; verify logits/labels against PyTorch.
3. Measure board latency (batch 1, warm-up, median/p95, thermal state). Energy only with a meter.
4. Fit a simple proxy-to-board calibration; re-rank the front; select by constraint/knee.
5. Evaluate test **once** per seed; report mean ± std, macro P/R/F1, confusion matrix.
6. **Gate:** the selected model meets the declared latency/size cap on the board, or the paper says no feasible candidate.

### Phase 6 — CIFAR-100 and cross-dataset check

1. Repeat the search/selection protocol on CIFAR-100.
2. Report the two fronts separately; do not pool CIFAR-10 and CIFAR-100 numbers.
3. **Gate:** the same adaptive-KD direction helps on both, or the difference is reported.

### Phase 7 — Ablations and paper

1. E1–E7 tables; hypervolume/IGD; seed variance.
2. Compare with the base paper at matched params/FLOPs, not just accuracy.
3. Write the related-work gap: fixed KD, single objective, post-hoc hardware metrics.
4. State negative results and missing measurements (energy/board) honestly.

---

## 6. Paper contributions to aim for

1. **Mechanism:** capacity-conditioned adaptive KD changes the accuracy–cost Pareto front relative to fixed KD.
2. **Method:** hardware-aware NSGA-II at an equal candidate budget produces a better front than random search and accuracy-only selection.
3. **Empirical (optional):** proxy latency misranks models relative to the target board; top-k board calibration changes the selected operating point.

Two strong contributions are enough. Do not claim three and support only one with an ablation.

---

## 7. Risks and non-negotiable checks

| Risk | Check |
|---|---|
| Search space too small | Audit max params/FLOPs; must reach ~0.18 M / ~35 M for the base-paper comparison |
| Teacher logits mismatched | Verify shape, class order, normalization, and test accuracy before training |
| Adaptive KD has no effect | Run E1 first; if flat, report it and reconsider the proxy/T |
| NSGA-II is just a ranker | Unit-test full loop; equal-budget random baseline |
| Pareto archive selects max accuracy | Predeclare constraint/knee; report multiple operating points |
| Test leakage | Search/select on validation; test once after freezing |
| Energy claimed but not measured | Mark `not_measured`; do not infer from latency/FLOPs |
| Board not available | Label latency as proxy; do not call it edge-validated |
| Seed confound | Same seed(s) for all candidates; 3 seeds for final comparisons |
| Search cost hidden | Report GPU-hours, candidate count, teacher time, measurement time |

---

## 8. One-sentence positioning

> **A capacity-conditioned KD policy changes the accuracy–cost Pareto front of a hardware-aware architecture search, and the resulting front gives better feasible models on a real edge budget than fixed-KD or accuracy-only search.**

The experiment that would falsify it: at matched architecture/seed/budget, adaptive KD does not improve the front, or NSGA-II does not beat random search at equal candidate budget.
