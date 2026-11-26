# ML-Book Readiness Analysis

**Question:** I know how to train and use a model, but I know nothing about distillation, CNNs, or NAS. Does `docs/ml-book/` give me enough context to start working on `Problem Statement.md`?

**Short answer:** **Yes for starting; no for finishing.** The book gives you the conceptual model and a runnable scaffold. It does not give you a paper-grade experiment harness, a pretrained ResNet-18 teacher, a real NSGA-II loop, FLOPs counting, multi-seed statistics, or edge hardware measurement. You will need to add those yourself (or with help).

**Book size:** 15,114 words of markdown, 1,283 lines of Python across 5 projects. That is a compact project book, not a full ML course. It is unusually honest about measurement boundaries, which is a strength you should keep.

---

## 1. What the book actually contains

| Project | What you build | Code | Dataset | Main skill |
|---|---|---|---|---|
| 1 | A CNN from a raw PyTorch loop | `train_cnn.py` (250 lines) | MNIST / Fashion-MNIST | Tensors, conv, loss, gradients, training curves, metrics |
| 2 | Teacher, label-only student, distilled student | `distill.py` (249 lines) | MNIST / Fashion-MNIST | Logits, soft targets, temperature, KL, controlled comparison |
| 3 | Configurable model factory + random NAS | `search.py` (220 lines) | MNIST / Fashion-MNIST | Search space, candidate budget, validation-only selection |
| 4 | Resource measurement + Pareto selection | `multiobjective.py` (153 lines) | Illustrative + untrained local models | Latency/size metrics, dominance, constraints |
| 5 | Integrated adaptive teacher-guided NAS | `run_search.py` (377 lines), `plot_results.py` | CIFAR-10 / CIFAR-100 | Adaptive alpha, evolutionary archive, local latency, one final test |

Supporting docs: `Intro.md` (a 1,059-line plain-language explainer), `learning-roadmap.md`, `prerequisites.md`, `research-methods.md`, `glossary.md`, `troubleshooting.md`, `references.md`, and per-project `exercises.md`, `solutions.md`, `project-report.md`.

`docs/Intro.md` and `docs/ml-book/summary.md` are identical (16,565 bytes each). Read one, not both.

---

## 2. Concept coverage vs what your paper needs

| Topic | Where it is taught | Depth | Enough for the paper? |
|---|---|---|---|
| What a neural network is; weights vs architecture | Intro, P1 | Good intuition | Yes |
| Forward pass, loss, gradients, backprop, optimizer | P1 lessons 1–2 | Good, with hand examples | Yes |
| Convolution, feature maps, shapes, pooling | P1 lesson 3 | Good basics; one worked example | Yes for simple CNNs; no ResNet/BN/depthwise detail |
| Training/validation/test, leakage, metrics | P1 lesson 4, `research-methods.md` | Good discipline | Yes |
| Precision/recall/confusion matrix | P1 lesson 4; `train_cnn.py` | Partial: macro P/R, no F1 | Add F1 |
| Knowledge distillation: logits, soft targets, T, KL, T² | P2 lessons 1–3 | Good; one-batch code | Yes for output KD |
| Feature/relation KD, teacher-student capacity gap | Mentioned only as "do not add complexity yet" | Missing | Read literature; optional experiment |
| NAS: search space, random search, fair evaluation | P3 lessons 1–3 | Good basics | Yes for a discrete space |
| DARTS / differentiable NAS / bi-level optimization | Not taught; only named in the base paper | Missing | You must read DARTS separately if you compare to it |
| Evolutionary search | P3 lesson 3; P5 code | Partial: mutation + Pareto archive | Add crossover, selection, replacement |
| NSGA-II: non-dominated sort, crowding, elitism | P4/P5 mention; `nsga-2.py` has sort+crowding | Partial: ranking only, no loop | Implement the full loop or use `pymoo` |
| Multi-objective metrics: hypervolume, IGD, spacing | Not taught | Missing | Add for paper-grade comparison |
| Edge metrics: params, bytes, latency, energy | P4 lessons 1–3, `deploy-and-measure.md` | Good protocol; honest boundaries | Yes for protocol; add FLOPs |
| FLOPs/MACs counting | Mentioned as a concept, no code | Missing | Add `thop`/`fvcore`/`ptflops` |
| Energy measurement | Protocol only; always `not_measured` | Missing hardware/instrument | Decide scope; do not fake |
| Multi-seed runs and variance | `research-methods.md` says do it; no harness | Partial | Add runner + aggregation |
| Literature review / related work | `references.md` has 9 items, mostly 2015–2019 | Thin | Do a 2020–2025 review |
| Paper writing | `project-report.md` template, viva questions | Partial | Use it as a checklist, not a draft |

**Rule of thumb:** the book covers ~80% of the *concepts* you need to understand the project, but only ~40–50% of the *implementation* you need for a paper. It is a scaffold, not a harness.

---

## 3. What you will be able to do after each project

### After Project 1
You can explain and code: a tensor batch, a convolution by hand, a CNN forward pass, cross-entropy, backpropagation, an optimizer step, a train/validation loop, a confusion matrix, and why the test set stays untouched. You can read `train_cnn.py` without guessing.

You still cannot: build a ResNet, load a pretrained CIFAR model, explain batch normalization in depth, or compute FLOPs.

### After Project 2
You can explain and code: logits vs probabilities, temperature-scaled soft targets, KL divergence, the `alpha * CE + (1-alpha) * T² * KL` objective, why the teacher is frozen and in `eval()`, and why `T²` compensates for gradient scaling. You can run a controlled CE-vs-KD comparison.

You still cannot: port KD to CIFAR RGB (the code is MNIST-only), handle a heterogeneous teacher/student pair, or explain capacity-gap literature.

### After Project 3
You can explain and code: a configuration dict, a model factory, a random search, a candidate budget, validation-only selection, and the difference between a validation score and a test score.

You still cannot: implement DARTS, weight sharing, or a full evolutionary loop with crossover and replacement. The book's search is random search; the "evolution" lesson is conceptual.

### After Project 4
You can explain and code: parameter count vs file size vs peak RAM, FLOPs vs latency, a timing protocol with warm-up and repeats, Pareto dominance, hard constraints, and why four objectives do not choose one winner.

You still cannot: compute FLOPs in code, measure energy, or run NSGA-II selection. The code benchmarks untrained models for latency and explicitly does not claim accuracy.

### After Project 5
You can explain and code: a CIFAR-10 search loop, a capacity proxy, an adaptive alpha formula, a Pareto archive, mutation, local latency measurement, and a one-time final test. You can run a smoke-scale search and inspect the records.

You still cannot: use a pretrained ResNet-18 teacher (the book trains a small CNN from scratch), run a full NSGA-II, report multi-seed variance, or measure a Raspberry Pi. The book says this explicitly.

---

## 4. Specific gaps between the book and your problem statement

### 4.1 No pretrained ResNet-18 / CIFAR teacher

The book's `TeacherCNN` is a 3-stage CNN (~0.29 M parameters), trained from scratch on CIFAR in Project 5. Your professor wants `edadaltocg/resnet18_cifar10` (timm, ~11.2 M parameters, 94.98% test accuracy). The book says:

> "A research extension can replace it with a CIFAR-adapted ResNet and document initialization, licensing, preprocessing, and compute."

So this is a known extension, not a covered lesson. You will need:
- `timm` and `detectors` (the model card uses `timm.create_model("resnet18_cifar10", pretrained=True)`), or an equivalent checkpoint loader.
- CIFAR normalization constants and class order verification.
- A teacher evaluation on the validation split, and one final test evaluation.
- `teacher.eval()`, `teacher.requires_grad_(False)`, and no-grad inference.

### 4.2 Projects 1–3 are MNIST, not CIFAR

`train_cnn.py`, `distill.py`, and `search.py` use 1-channel 28×28 inputs. CIFAR is 3-channel 32×32. Only Project 5 is CIFAR. If you follow the book in order, your first KD experiment is on grayscale digits, then you must port the model factory and training loop to RGB. That port is not hard, but it is not taught.

### 4.3 No DARTS / bi-level optimization

The base paper uses DARTS. The book uses random/evolutionary search over a discrete space and does not teach DARTS's supernet, continuous relaxation, or bi-level optimization. If you want to compare to the base paper's *method* (not just its reported numbers), you need to read DARTS and decide whether to implement a baseline. The book's approach is a different search paradigm, which is fine, but you must be able to explain the difference.

### 4.4 No full NSGA-II

The book is explicit:

> "This is an understandable evolutionary baseline, not a claim to implement NSGA-II: it lacks NSGA-II crowding-distance selection and formal population replacement."

`run_search.py` does Pareto archive + one-field mutation. `src/experiments/multi-objective-neural-arch-search/nsga-2.py` does non-dominated sorting and crowding distance, but only over a fixed JSON of 12 mock records; it does not generate, train, or evolve candidates. The professor's requirement #2 says: if you only evaluate a fixed set, call it **Pareto-based candidate selection**, not NSGA-II. You need to implement the full loop (population init, tournament selection, crossover, mutation, evaluation, non-dominated sort, crowding, elitist replacement) or use a validated library such as `pymoo`.

### 4.5 No FLOPs counting

The book reports parameter count and checkpoint bytes, not FLOPs. Your professor requires FLOPs. Add a counter (`thop`, `fvcore`, `ptflops`, or a custom conv/linear counter) and document whether you report MACs or FLOPs, and at what input resolution.

### 4.6 No F1 / multi-seed statistics

Project 1 has macro precision and recall but not F1. Project 5 reports accuracy only. No script aggregates multiple seeds into mean ± std or confidence intervals. For a paper, add:
- macro precision, recall, F1;
- per-class confusion matrix;
- 3 seeds for key comparisons;
- mean ± std and a paired test or bootstrap CI for small differences.

### 4.7 No energy / board measurement

The book's protocol chapter is good, but the code always writes `energy_status: "not_measured"`. There is no Raspberry Pi/Jetson code, no power meter integration, no ONNX Runtime benchmark. If you do not have the hardware, you cannot claim four-objective optimization. Decide the scope with your professor before running.

### 4.8 No literature review

`references.md` has 9 entries, mostly foundational (LeCun 1998, Hinton 2015, Deb 2002, Real 2017, Tan & Le 2019). Your professor asks for recent related work on KD, NAS, and multi-objective optimization. You need a 2020–2025 review: KD surveys, DARTS variants, hardware-aware NAS (MnasNet, OFA, BigNAS, ProxylessNAS), multi-objective NAS (NSGA-Net, DPP-Net), and edge benchmarks. The book cannot do this for you.

### 4.9 No experiment tracking / orchestration

There is no run-ID schema, config hash, git commit capture, resumable runner, or aggregation script. For 20–40 candidates × 3 seeds, you need this or you will lose results. The book's JSON logs are a good starting schema; extend them.

---

## 5. Code-quality issues you should know before running anything

These are not style nitpicks; they affect whether you get results.

### Critical: `run_search.py` crashes before saving results

`docs/ml-book/project-05-adaptive-teacher-guided-nas/code/run_search.py` uses `plt.subplots(...)` at line 341 and `plt.close(...)` at line 352, but it never imports `matplotlib.pyplot`. There is no `import matplotlib` anywhere in the file. After all candidates are trained, the script raises `NameError: name 'plt' is not defined` **before** writing `results.json` at line 372. You lose the structured results (checkpoints and printed logs remain). Fix: add `import matplotlib.pyplot as plt` at the top, or move the plotting into a try/except so results are saved first.

### Final selection is accuracy-only, not Pareto

`run_search.py` line 332:

```python
selected = max(archive, key=lambda item: item["accuracy"])
```

The script builds a Pareto archive, then selects the most accurate member. That is accuracy-only selection. It defeats the multi-objective purpose: the most accurate model is often the largest/slowest. For the paper, select by a declared rule: a hard latency/size constraint, a knee point, or a device profile. Report the rule before seeing the test set.

### Objectives are 3, not 4

`run_search.py` uses accuracy, latency, and `state_dict_bytes`. Parameters and FLOPs are logged but not objectives; energy is `None`/`not_measured`. The problem statement says four objectives. Either add measured energy (requires hardware) or describe the work as "three measured objectives + energy reported as unavailable."

### Different seed per candidate

`run_search.py` calls `seed_all(args.seed + candidate_id + 1)` for each candidate. `search.py` does the same with `args.seed + candidate_id`. This gives every candidate a different random seed, so architecture and seed are confounded: a candidate may look better because it got a luckier initialization, not because the architecture is better. For fair comparison, use the same seed(s) for all candidates, or run multiple seeds per candidate and compare means.

### `search.py` and `distill.py` are MNIST-only

`CandidateCNN` uses `in_channels=1`; `SmallCNN` uses 1-channel input. They will fail on CIFAR's 3-channel images unless you change the first layer and the classifier shape. Project 5 is the CIFAR template.

### `src/experiments/distilation/distil.py` is empty

The file is 0 bytes. There is no distillation implementation in `src/`; only the book's MNIST `distill.py`. The professor's update says distillation is "not run yet" — the repo confirms it.

### `nsga-2.py` is a ranker, not a search

`src/experiments/multi-objective-neural-arch-search/nsga-2.py` loads `model_evaluations.json`, computes non-dominated fronts and crowding distances, and prints them. It does not initialize a population, select parents, cross over, mutate, retrain, or replace a population. The print label "NSGA-II multi-objective results" overclaims. Rename it or extend it.

### Mock data is not physical

`model_evaluations.json` has `"mock_data": true` and a warning. The values are invented. A d3 [16, 32, 64] k5 model is ~66 K parameters (~0.25 MB fp32), but the mock says 4.00 MB. Do not use these numbers in any paper table, figure, or claim. They are only a wiring test for the selector.

### Search space is too small for the base-paper comparison

See `01-base-paper-analysis.md` §7. The current space maxes out around 66 K params / 15.6 M FLOPs; the base paper's students are 0.14–0.25 M / 25.9–48.5 M. To compare at matched budget, widen the space (e.g., channels up to 128/192, depth 3–4) and audit parameter/FLOP counts before the search.

---

## 6. A realistic study path for you

Assumes ~3–4 focused hours per day and a CPU laptop for the small runs. Do the tiny budgets first; do not start with full CIFAR.

### Day 1 — Foundations (P1)
- Read `docs/Intro.md` (1 hour). It is the best plain-language explanation in the repo.
- Read P1 lessons 1–4 (2 hours).
- Run:
  ```bash
  cd docs/ml-book
  python3 project-01-ml-and-cnn/code/train_cnn.py --dataset mnist --epochs 2 --batch-size 128 --train-limit 12000 --test-limit 2000
  ```
- Inspect `artifacts/project1/run.json` and `confusion_matrix.png`. Explain every key in the JSON.
- You should be able to answer: what is a logit, why CE takes logits, what a feature map is, why the test set is untouched.

### Day 2 — Distillation (P2)
- Read P2 lessons 1–3 (2 hours).
- Run:
  ```bash
  python3 project-02-knowledge-distillation/code/distill.py --epochs 3 --limit 12000 --temperature 4 --alpha 0.5
  ```
- Compare `student_ce` vs `student_kd` in `artifacts/project2/results.json`. Check that the teacher is frozen, that `T²` is applied, and that CE and KL are logged separately.
- Hand-check the one-batch loss example in lesson 2. If you cannot explain `T²`, re-read before moving on.

### Day 3 — Search (P3)
- Read P3 lessons 1–3 (2 hours).
- Run:
  ```bash
  python3 project-03-neural-architecture-search/code/search.py --candidates 6 --epochs 2 --train-limit 6000 --test-limit 1000
  ```
- Inspect `search_results.json`. Note that each candidate is trained from scratch and selected on validation; the test is used once.
- You should be able to explain why random search is a baseline, and why a larger search can overfit validation.

### Day 4 — Multi-objective (P4)
- Read P4 lessons 1–3 and `deploy-and-measure.md` (2 hours).
- Run:
  ```bash
  python3 project-04-multi-objective-edge-ai/code/multiobjective.py
  ```
- Hand-check the illustrative Pareto example (A, B, C, D). Explain why D is dominated and why C is not dominated by A.
- Note that the latency benchmark uses untrained models and synthetic inputs; it is a protocol demo, not a result.

### Day 5 — Integrated system (P5)
- Read `README.md`, `design-and-requirements.md`, `adaptive-mechanism.md`, `experiments.md`, `ablation-study.md`, `final-evaluation.md` (3 hours).
- Fix the `plt` import (one line) before running.
- Run the smoke test:
  ```bash
  python3 project-05-adaptive-teacher-guided-nas/code/run_search.py --dataset cifar10 --train-limit 2000 --test-limit 500 --teacher-epochs 1 --student-epochs 1 --initial-population 2 --generations 1 --seed 53
  ```
- Inspect `artifacts/project5/results.json`. Confirm that `alpha_ce`, `kd_weight`, `energy_status`, and `pareto_archive` are present.
- This is a wiring test, not a result. Do not report the numbers.

### Day 6 — Port to CIFAR + ResNet-18
- Replace the book's `TeacherCNN` with the pretrained `resnet18_cifar10` (timm/detectors).
- Evaluate the teacher on the validation split; record accuracy and class order.
- Run one fixed student with CE and with KD; compare. This is your first real KD signal.
- Add a FLOPs counter and a macro-F1 metric.

### Day 7 — Plan the real experiments
- Freeze the search space and audit params/FLOPs for every legal config.
- Decide the compute budget (Modal A100 credits) and the energy scope (measure or `not_measured`).
- Write the experiment matrix from `03-architecture-review.md`.
- Do not run the full search until the teacher eval and KD smoke test pass.

**Total:** ~20–25 focused hours to reach a working CIFAR/ResNet-18 KD smoke test. That is enough to start; it is not enough to finish the paper.

---

## 7. Minimum knowledge checklist

If you can answer these without notes, you are ready to implement the core experiments:

1. What is a logit, and why does cross-entropy take logits instead of probabilities?
2. What does temperature do to a softmax distribution, and why multiply the KL term by `T²`?
3. Why must the teacher be in `eval()` mode and have `requires_grad_(False)`?
4. What is the difference between a model's architecture and its weights?
5. What is a search space, and why does a larger space need a larger evaluation budget?
6. What does NSGA-II add over simple Pareto ranking? (Non-dominated sorting, crowding distance, elitist replacement.)
7. Why can a model with fewer parameters be slower than one with more parameters?
8. Why is validation accuracy used for selection and test accuracy only once?
9. What is an ablation, and what is the correct ablation for "adaptive KD"?
10. What does "adaptive" mean in your project, and what experiment would falsify it?

If question 6 or 10 is unclear, that is the next thing to study. They are the core of your contribution.

---

## 8. Verdict

**The book is good enough to start, and better than most beginner resources on measurement honesty.** It will teach you what distillation is, how a CNN works, what a search space is, and why Pareto selection matters. It will not teach you how to run a paper-grade search on CIFAR-10 with a pretrained ResNet-18, because that is beyond its scope.

Use it as:
- a **concept book** for weeks 1–2,
- a **code skeleton** for the training/KD/search loops,
- a **discipline checklist** (validation/test separation, `not_measured` for energy, no invented results).

Do not use it as:
- a complete experiment harness,
- a source of results,
- a substitute for a literature review,
- a reason to skip the missing NSGA-II, FLOPs, multi-seed, and hardware work.

The gap is bridgeable, but you should budget for it explicitly. If you try to run the full search before fixing the search-space capacity, the plotting bug, and the seed policy, you will get numbers that are hard to defend.
