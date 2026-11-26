# Base Paper Analysis

**Paper:** Haozhe Shen, Wenjun Li, Yilin Li, Keqiang Yue, Ruixue Li, Yuhang Li, "Research on Compression of Teacher Guidance Network Use Global Differential Computing Neural Architecture Search," *2022 5th International Conference on Artificial Intelligence and Big Data (ICAIBD)*, 2022.
**DOI:** 10.1109/ICAIBD55127.2022.9820338
**Code/data released:** none found in the paper.
**Read against:** `docs/Problem Statement.md` and the professor's revision requirements.

---

## 1. One-paragraph summary

The paper combines knowledge distillation (KD) with a DARTS-style differentiable architecture search. A large teacher (ResNet-50, VGG-19, DenseNet-201, Inception-V3, ResNet-152) provides softened class probabilities. The search space is a cell-based supernet with low-cost operations (dilated convolution, depthwise-separable convolution, pooling). Architecture parameters are relaxed with sigmoid gates and optimized bi-level: weights on the training loss, architecture on the validation loss plus a KD loss and a "zero-one" gate regularizer. After search, the selected cells are stacked into a tiny student and retrained with teacher guidance. On CIFAR-10 the students are 0.14–0.25 M parameters (≈99% smaller than the teacher) with 93.4–94.6% accuracy, i.e. roughly 1–2 points below the teacher. CIFAR-100 and a 117-class fruit/vegetable dataset are also reported, and ONNX/MNN models are timed on a Jetson TX2 and a Raspberry Pi.

The engineering result is real and useful: extreme compression with a modest accuracy drop, across several teachers and datasets, with an edge deployment demonstration. The paper is **not** a multi-objective or adaptive-KD study, and it does not claim to be. That is exactly where the problem statement can improve on it.

---

## 2. Method in plain language

### 2.1 Search space

- A cell is a DAG with two input nodes, two intermediate nodes, and one output node.
- Each intermediate node is a weighted sum of operations applied to earlier nodes.
- Operations are restricted to low-complexity choices: dilated convolution, depthwise-separable convolution, pooling.
- Each operation has a continuous architecture coefficient `α`; a sigmoid `σ(α)` acts as a gate:

```
o(i,j)(x) = Σ_{o ∈ O} σ(α_o^{i,j}) · o(x)
```

This is a DARTS-family relaxation, but with independent sigmoid gates rather than a softmax over operations.

### 2.2 Bi-level optimization

```
min_α  L_val(w*(α), α)
s.t.   w*(α) = argmin_w L_train(w, α)
```

Architecture parameters are updated on validation loss; weights are updated on training loss. The paper does not state which split supplies the KD term, nor how the final discrete architecture is extracted from the sigmoid gates.

### 2.3 Loss

The total architecture loss is:

```
L_total = λ1 · L_val(w*(α), α)
        + (1 − λ1) · L_soft
        + λ2 · L_0−1
```

where `L_soft` is the temperature-softened distillation loss (teacher soft targets vs student soft outputs), and

```
L_0−1 = −(1/N) Σ_i (σ(α_i) − 0.5)^2
```

The negative sign means minimizing `L_0−1` pushes each gate away from 0.5, toward 0 or 1. This is a binarization regularizer, borrowed from Fair DARTS-style work, intended to reduce ambiguous/skip-heavy cells.

### 2.4 Training and deployment

- CIFAR: 600 epochs per searched student, batch size 128, `λ1=0.8`, `λ2=0.1`, `T=10`.
- Fruit dataset: 600 epochs, batch size 4, `λ1=0.7`, `λ2=0.1`, `T=5`.
- After search: stack the cells into a small network and retrain under teacher guidance.
- Deployment: convert to ONNX and MNN; measure frame rate on Jetson TX2 and Raspberry Pi.

---

## 3. Reported results

### CIFAR-10 (Table I)

| Model | Params | Param reduction | Accuracy | FLOPs |
|---|---:|---:|---:|---:|
| ResNet-50 (teacher) | 25.56 M | — | 95.54% | 1304.73 M |
| Student | 0.18 M | 99.28% | 94.55% | 34.88 M |
| VGG-19 (teacher) | 38.96 M | — | 95.02% | 418.39 M |
| Student | 0.14 M | 99.64% | 93.99% | 25.89 M |
| DenseNet-201 (teacher) | 18.1 M | — | 94.80% | 1.39 G |
| Student | 0.204 M | 98.88% | 93.37% | 36.58 M |
| Inception-V3 (teacher) | 22.13 M | — | 96.45% | 3.4 G |
| Student | 0.21 M | 99.06% | 94.53% | 40.29 M |
| ResNet-152 (teacher) | 58.16 M | — | 94.30% | 3.74 G |
| Student | 0.15 M | 99.74% | 93.59% | 28.20 M |

### CIFAR-100 (Table II)

| Teacher | Teacher acc. | Student params | Student acc. | Drop |
|---|---:|---:|---:|---:|
| ResNet-50 | 78.29% | 0.43 M | 75.80% | 2.49 |
| VGG-19 | 77.31% | 0.42 M | 75.66% | 1.65 |
| DenseNet-201 | 78.74% | 0.55 M | 75.42% | 3.32 |
| Inception-V3 | 77.04% | 0.37 M | 73.97% | 3.07 |
| ResNet-152 | 78.00% | 0.47 M | 76.83% | 1.17 |

### Fruit/vegetable dataset (Table III, 117 classes)

| Teacher | Teacher acc. | Student params | Student acc. | Drop |
|---|---:|---:|---:|---:|
| ResNet-50 | 91.15% | 0.203 M | 90.71% | 0.44 |
| DenseNet-201 | 91.97% | 0.20 M | 90.38% | 1.59 |
| ResNet-152 | 91.42% | 0.25 M | 89.62% | 1.80 |

**Observations:**
- The CIFAR-10 claim ("accuracy decline within 1–2%") holds for the rows shown.
- CIFAR-100 drops are larger (1.17–3.32 points); the paper does not claim "within 1%" there, but the abstract's "similar performance" is generous for the 3.3-point case.
- The best CIFAR-10 operating point for comparison is: **0.18 M params, 34.88 M FLOPs, 94.55%**.
- No standard deviations, seeds, or per-class metrics are reported.

---

## 4. What the paper does well

1. **End-to-end pipeline.** It connects teacher training, KD, differentiable search, cell stacking, retraining, export, and edge timing. Many NAS papers stop at search.
2. **Extreme compression with a modest CIFAR-10 loss.** 99% parameter reduction at roughly 1–2 points below the teacher is a credible engineering result.
3. **Breadth.** Five teachers, two public datasets, one engineering dataset, two edge devices.
4. **Honest discussion of one weakness.** It explicitly says that search and KD hyperparameters are chosen by human experience and can lead to local optima. This is the opening for an adaptive method.
5. **Deployment evidence.** ONNX/MNN conversion and TX2/Pi frame-rate measurements, even if the protocol is thin.

---

## 5. Limitations

I separate **method limitations** (what the method cannot do), **evaluation limitations** (what the paper does not measure or report), and **scope limitations** (what it deliberately does not cover). This matters for a fair related-work section.

### 5.1 Method limitations

**L1. Single-objective search: accuracy only.**
The search objective (Eq. 3 and Eq. 7) is validation loss/accuracy plus KD and gate regularizers. Parameters, FLOPs, latency, energy, and memory are **not** in the objective; they appear only in the results tables after the search. Consequences:
- The method returns one compressed student per teacher, not a set of operating points.
- There is no way to ask "give me the best model under 20 ms and 1 MB."
- The compression ratio is an outcome, not a constraint, so the same method cannot target a specific device budget.

This is the most important gap relative to `Problem Statement.md`, which asks for four simultaneous objectives.

**L2. Fixed, hand-set distillation hyperparameters.**
`λ1`, `λ2`, and `T` are fixed per dataset (0.8/0.1/10 for CIFAR; 0.7/0.1/5 for fruit). The same KD strength is applied to every candidate and every stage. The paper's own discussion admits:

> "we found that hyperparameters selection in the search process and knowledge distillation are designed through human experience. This will bring about the problem that the searched structure falls into the local optimal solution, which will also be one of the directions that need to be improved in the future."

This is the direct hook for the problem statement's "adaptive teacher guidance." The paper motivates the idea that a teacher suitable for one student may not be suitable for another (citing *Search to Distill*), but it does not implement a mechanism that adapts guidance to the student. The searched student is only *implicitly* teacher-sensitive because KD is in the search loss.

**L3. DARTS-family instability and unspecified discretization.**
- Sigmoid gates plus a zero-one regularizer are a heuristic patch for ambiguous/skip-heavy cells; there is no analysis of architecture collapse or gate saturation.
- The final discrete architecture extraction rule is not described (top-1 gate? threshold? per-node?).
- Bi-level optimization with shared supernet weights can misrank architectures; no weight-sharing bias analysis.
- No search cost, supernet memory, or search wall-clock is reported, despite 600-epoch student training.

**L4. No explicit control of model capacity.**
The search space is cell-based and operation-only. There is no explicit width/depth multiplier, so the compression ratio is whatever the cell yields. The students cluster at 0.14–0.25 M parameters; the method cannot be asked for 0.5 M or 1 M. This makes it hard to compare at matched parameter/FLOP budgets.

**L5. Teacher guidance is not capacity-aware.**
The teacher is fixed and large. There is no teacher selection, no assistant teacher, no capacity-gap handling, and no check that the teacher's soft targets are calibrated for a tiny student. The paper's own citation of the teacher-student suitability problem is not operationalized.

### 5.2 Evaluation limitations

**L6. Single-run numbers, no variance.**
No seeds, no mean ± standard deviation, no confidence intervals. A 1-point difference could be seed noise. For a 2022 conference paper this is common but weak; for our paper it is not acceptable.

**L7. No KD/NAS ablation.**
There is no row for:
- search without KD,
- KD without search (fixed student),
- search with KD but without the zero-one loss,
- search with a different `T` or `λ1`.
Therefore the paper cannot attribute the result to KD, to the search, or to the gate regularizer. The abstract's claim that the searched student is "more sensitive to the teacher" is not isolated experimentally.

**L8. No compression baselines.**
The discussion claims "higher compression rate and lower accuracy loss" than existing compression methods, but there is no table comparing pruning, quantization, low-rank decomposition, or manual lightweight models under the same budget. The comparison is rhetorical, not experimental.

**L9. No precision/recall/F1, no per-class or calibration analysis.**
Only top-1 accuracy is reported. For a 117-class fruit dataset, per-class behavior and confusion would be informative. For CIFAR-10/100, macro F1 would catch class imbalance effects (CIFAR-10 is balanced, CIFAR-100 is balanced, so accuracy is less misleading, but the paper does not say).

**L10. Split and test protocol not described.**
CIFAR-10 has 50k train / 10k test. DARTS normally splits the 50k into train/validation (e.g., 25k/25k) for the bi-level optimization. The paper does not state the split, whether the validation set is reused for final model selection, or whether the test set is touched during search. This is a reproducibility and leakage risk.

**L11. FLOPs reporting is underspecified.**
The FLOPs column has no input resolution, counting tool, or convention (MACs vs FLOPs; conv only vs conv+BN+linear). Cross-row comparisons are therefore not verifiable. Example: VGG-19 at 32×32 is roughly 0.4 GFLOPs, consistent with the table's 418 M, while the ResNet-50 value (1.30 G) is harder to reconcile with a single 32×32 protocol without the counting details. Do not reuse these numbers as if they were measured under one protocol.

**L12. No code, no seeds, no compute budget.**
The paper does not link code or artifacts. The search cost, teacher training cost, and total GPU hours are absent. Reproducing 600-epoch searches is expensive, and the reader cannot tell what was actually run.

### 5.3 Scope limitations

**L13. Classification only.**
CIFAR-10/100 and a fruit classification dataset. No detection, segmentation, or other edge tasks. The paper's "universality for CNN classification networks" claim is limited to classification.

**L14. Cell-based search only.**
No macro search (number of cells, stage widths, resolution), no depthwise/width joint search, no quantization-aware search. The deployed model is still a float CNN; no INT8 or pruning.

**L15. Hardware evidence is throughput-only.**
Frame rate on TX2/Pi is reported, but no energy, peak memory, batch size, precision, thread count, warm-up, thermal state, or p95 latency. The abstract says "reasoning time decreases significantly," which is supported by FPS, but the paper does not claim energy. The problem statement does claim energy, so this is a gap our paper must address honestly.

---

## 6. How the problem statement improves on the base paper

`docs/Problem Statement.md` proposes:

> "Adaptive Teacher-Guided Multi-Objective Neural Architecture Search for Lightweight Edge Intelligence."

The intended improvements are:

| Base-paper limitation | Problem-statement response | Mechanism to implement | Evidence needed | Main risk |
|---|---|---|---|---|
| L1: accuracy-only search | Four objectives: accuracy, latency, energy, size | NSGA-II / Pareto selection over measured or proxied costs | Pareto front; hypervolume; best accuracy at a latency/size cap | Many-objective dilution; compute cost |
| L2: fixed KD hyperparameters | "Adaptive teacher guidance" | Capacity-conditioned CE/KD balance; optionally a dynamic schedule | Fixed-KD vs adaptive-KD vs no-KD vs reversed, at matched architecture/seed/budget | Effect may be small; weak teacher |
| L3/L4: DARTS instability and no capacity control | Discrete, configurable student space (depth, channels, kernel, op) | Model factory + evolutionary search | Equal-budget random vs NSGA-II; valid candidate coverage | Search space may be too small (see §7) |
| L15: post-hoc FPS only | Real edge measurement and feedback | ONNX export; board latency; energy if instrumented | Board vs proxy rank correlation; measured J/request | No board / no power meter |
| L6–L12: weak evaluation | Reproducible protocol | Seeds, P/R/F1, ablations, test-once, environment lock | Mean ± std; ablation table; raw JSON | Time and compute |

**What is genuinely new here?**
Not "KD + NAS": that combination is already in the base paper and in prior work it cites (*Search to Distill*, Liu et al. 2020; *Block-wisely Supervised NAS with KD*, Li et al. 2020). Not "NSGA-II": that is an off-the-shelf algorithm. The defensible novelty is the **specific mechanism + evidence**:

1. **Capacity-conditioned KD as a search-time training policy.** The claim is that a single fixed KD strength is suboptimal across a heterogeneous architecture space; conditioning the CE/KD balance on a capacity proxy improves small-candidate accuracy and changes the accuracy–cost Pareto front. This directly answers the base paper's admitted hyperparameter limitation.
2. **Hardware-aware multi-objective search over a deployable discrete space.** The claim is that an equal-budget NSGA-II search produces a better accuracy–latency–size front than random search or accuracy-only selection, and that the front contains usable operating points at device constraints.
3. **Measured edge validation (optional third contribution).** The claim is that proxy latency misranks models relative to the target board, and a small calibration set of board measurements re-ranks the front correctly. This is only a contribution if real hardware is measured.

A paper with (1) and (2) well evidenced is a credible 2-contribution paper. Add (3) only if the hardware/energy data exists. Do not claim three contributions and then support only one with an ablation.

---

## 7. The uncomfortable comparison problem

The base paper's best CIFAR-10 operating point is:

```
0.18 M params, 34.88 M FLOPs, 94.55% accuracy
```

The current project's intended search space (depth 1–3, channels up to [16, 32, 64], kernel 3/5) produces, analytically:

| Config | Params | FLOPs (2×MACs, 32×32) | Compared with base paper |
|---|---:|---:|---|
| d3 [16, 32, 64] k3 | 24.5 K | 5.6 M | ~7× smaller |
| d3 [16, 32, 64] k5 | 66.2 K | 15.6 M | ~2–3× smaller |
| d3 [32, 64, 128] k3 | 95.0 K | 20.7 M | closest, still below |
| d3 [48, 96, 192] k3 | 211.6 K | 45.1 M | matches the base-paper regime |
| d3 [64, 128, 256] k3 | 374.3 K | 79.0 M | larger than base paper |

(Assumptions: conv+BN+linear, one max-pool per block, 32×32 input, FLOPs = 2×MACs; these are analytical estimates, not measurements.)

**Implication:** the current space, as written in the professor update (`channels: [8, 16, 24, 32]`) and in the mock JSON (max `[16, 32, 64]`), cannot reach the base paper's 0.18 M / 34.9 M operating point. A fair "match the base paper at equal params/FLOPs" comparison requires widening the space to at least `[48, 96, 192]` or adding a width multiplier. Otherwise the comparison will either be at a much smaller budget (and lose on accuracy) or will invite the objection that the search space was chosen to make the method look efficient.

**Also:** the mock JSON's `model_size_mb` values are not consistent with the architectures. A d3 [16, 32, 64] k5 model is ~66 K parameters = ~0.25 MB in fp32; the mock says 4.00 MB. This confirms the mock data is illustrative, not physical. Do not put those numbers in a paper.

**Teacher-quality risk:** the recommended teacher, `edadaltocg/resnet18_cifar10`, reports **94.98% test accuracy** on its model card (timm `resnet18_cifar10`, 300 epochs, SGD). The base paper's ResNet-50 teacher is 95.54%. A 94.98% teacher has limited "dark knowledge" to transfer to a tiny student; KD gains may be small. Options:
- Use ResNet-18 as the primary teacher (as the professor asked) and report its accuracy honestly.
- Add a stronger teacher (ResNet-50 or WRN-40-2) as a teacher-quality ablation.
- Do not promise to beat 94.55% at 0.18 M; compare at matched params/FLOPs and report the gap.

---

## 8. What to claim, and what not to claim

**Safe claims (if the experiments support them):**
- "We replace the base paper's single accuracy objective with a hardware-aware Pareto search over a discrete, deployable space."
- "We condition the KD strength on student capacity and show, at matched architecture/seed/budget, that it changes small-candidate accuracy and the resulting front."
- "We report measured board latency (and energy only if instrumented) rather than post-hoc FPS."

**Unsafe claims:**
- "First to combine KD and NAS" — prior art exists (Search to Distill; Block-wisely Supervised NAS with KD).
- "Better than the base paper" on accuracy alone — the base paper's 94.55% at 0.18 M is a high bar; compare at matched params/FLOPs and matched training budget.
- "Four-objective optimization" if energy is not measured. Say "three measured objectives + energy reported as not measured" or "four objectives, with energy as an unmeasured constraint."
- "NSGA-II" if the code only ranks a fixed candidate set. Call it "Pareto-based candidate selection" unless the full loop (selection, crossover, mutation, replacement) is implemented.
- "Real edge deployment" if the latency is measured on a desktop or data-center GPU. Label it a proxy; measure the board separately.

---

## 9. Verdict

The base paper is a **solid 2022 engineering demonstration** of teacher-guided DARTS for extreme CNN compression, with a genuine edge deployment story. Its weaknesses are exactly the ones the problem statement targets: single-objective search, fixed KD hyperparameters, thin evaluation, and post-hoc hardware metrics. The problem statement is a **real improvement in intent**, but not yet in evidence.

The strongest paper is not "we added NSGA-II to KD-NAS." It is:

> **A capacity-conditioned KD policy changes the accuracy–cost Pareto front of a hardware-aware architecture search, and the resulting front gives better feasible models on a real edge budget than fixed-KD or accuracy-only search.**

That is a testable claim with a clear ablation. Everything else in the paper should support it.
