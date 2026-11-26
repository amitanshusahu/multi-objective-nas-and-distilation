# Analysis Reports — Index

Project: **Adaptive Teacher-Guided Multi-Objective NAS for Lightweight Edge Intelligence**
Base paper: Shen et al., *Research on Compression of Teacher Guidance Network Use Global Differential Computing Neural Architecture Search*, ICAIBD 2022, DOI `10.1109/ICAIBD55127.2022.9820338`.

No project files were modified. Only this `agent-workspace/analysis/` folder was created.

---

## Reports

| Report | What it answers |
|---|---|
| [`01-base-paper-analysis.md`](01-base-paper-analysis.md) | What the base paper does, its reported results, its limitations, and exactly how `Problem Statement.md` improves on it. Includes the comparison hazards and safe/unsafe claims. |
| [`02-ml-book-readiness.md`](02-ml-book-readiness.md) | Whether `docs/ml-book/` is enough for a beginner who knows "train and use a model" but not CNNs/KD/NAS. Includes concept coverage, gaps, code bugs, and a 7-day study path. |
| [`03-architecture-review.md`](03-architecture-review.md) | Whether `Architecture or Project Loop.md` fits the problem statement and improves on the base paper. Includes a revised architecture, objective design, NSGA-II requirements, adaptive-KD design, experiment matrix, and risks. |
| [`04-project-state-and-feasibility.md`](04-project-state-and-feasibility.md) | What is real vs mock vs missing in the repo, the environment audit, compute estimates, hardware/energy feasibility, and go/no-go gates. |
| [`05-next-architecture.md`](05-next-architecture.md) | The post-teacher architecture: student search, adaptive KD, full NSGA-II, edge validation, experiment matrix, budgets, and the phase-by-phase action plan. |
| [`06-budget-phone-plan.md`](06-budget-phone-plan.md) | Budget-scoped plan: no energy, phone browser/WASM as the edge device, 50-candidate pilot search, and a $11–21 experiment budget. |
| [`07-student-search-results.md`](07-student-search-results.md) | Measured 50-candidate NSGA-II/random results, KD ablation, and the honest claim boundary. |
| [`08-plan-to-beat-base.md`](08-plan-to-beat-base.md) | Architecture notes from the teammate’s SE-inverted residual plus the teacher recipe, and the concrete plan to reach ≥94.55% at matched capacity. |

---

## The five findings that matter most

1. **The base paper is single-objective and fixed-KD.** It searches for accuracy, then reports params/FLOPs after the fact; `λ1`, `λ2`, `T` are hand-set per dataset. It explicitly admits this limitation in its Discussion. That is the legitimate hook for adaptive KD + multi-objective search.

2. **The problem statement is an improvement in intent, not yet in evidence.** The repo contains no distillation code (`src/.../distil.py` is 0 bytes), no full NSGA-II loop, and only mock measurements. The `nsga-2.py` script ranks 12 invented records; it does not search. The paper claims need real experiments.

3. **The ml-book is enough to start, not enough to finish.** It teaches the concepts (CNN, KD, search, Pareto) and gives a runnable scaffold, but it is MNIST-first, uses a small from-scratch teacher, has no FLOPs counter, no full NSGA-II, no multi-seed harness, and no board/energy measurement. Budget ~20–25 hours to reach a CIFAR/ResNet-18 KD smoke test, then add the missing harness.

4. **The architecture fits the problem statement conceptually but omits the title's key mechanism.** "Adaptive" does not appear in the diagram; energy is in the loop but not measurable; the board is in the inner loop, which is infeasible for every candidate. Revise to a two-level loop (proxy search inside, board calibration outside), add explicit adaptive-KD and NSGA-II blocks, and separate validation from test.

5. **Three concrete risks can invalidate the comparison.**
   - The current search space maxes out around **66 K params / 15.6 M FLOPs**, while the base paper's students are **0.14–0.25 M / 25.9–48.5 M**. Widen the space (e.g., `[48, 96, 192]`) or the "matched budget" comparison is not fair.
   - The recommended ResNet-18 teacher is **94.98%** on CIFAR-10; the base paper's ResNet-50 teacher is **95.54%** and its best student is **94.55%** at 0.18 M. KD gains may be small; evaluate the teacher first and consider a stronger teacher ablation.
   - There is **no GPU, no Raspberry Pi/Jetson, and no power meter** here. Train on Modal (A100-40GB, workspace `amitanshusahu`); decide with your professor whether to measure energy or downgrade to three objectives and mark energy `not_measured`.

---

## The one-sentence positioning

> **A capacity-conditioned KD policy changes the accuracy–cost Pareto front of a hardware-aware architecture search, and the resulting front gives better feasible models on a real edge budget than fixed-KD or accuracy-only search.**

Everything else — NSGA-II, CIFAR-100, ONNX, the board — should support that claim, not replace it.
