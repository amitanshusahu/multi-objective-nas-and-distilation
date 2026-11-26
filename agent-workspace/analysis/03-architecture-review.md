# Architecture Review

**Reviewed:** `docs/Architecture or Project Loop.md` (53 lines, 2,062 bytes).
**Against:** `docs/Problem Statement.md` and the professor's revision requirements.
**Question:** Does this architecture suit the problem statement, and is it an improvement over the 2022 base paper?

**Short answer:** It fits the problem statement **conceptually** and points at three real improvements over the base paper, but as drawn it is a **pipeline diagram, not a research architecture**. It is missing the "adaptive" mechanism that gives the project its title, it puts unmeasurable energy and the physical board inside the inner loop, and it omits the baseline/ablation/validation discipline needed to support a paper claim. It is a good starting sketch; it is not yet sufficient.

---

## 1. What the diagram currently says

```
BIG TEACHER (ResNet-18/50)
        |
        | teaches
        v
Architecture Search
        |
        | generates student models
        v
Model A / Model B / Model C
        |
        | train with teacher guidance
        v
Evaluate
   | accuracy
   | latency
   | size
   | energy
        v
Multi-objective optimizer
        |
        v
Best candidates
        |
        v
Raspberry Pi
        |
        v
REAL measurements
        |
        v
Feed results back into search -> repeat
```

The loop is: teacher → search → candidates → KD training → evaluate accuracy/latency/size/energy → multi-objective selection → deploy on Pi → feed measurements back.

---

## 2. Fit to the problem statement

### What fits well

| Problem-statement element | Diagram element | Fit |
|---|---|---|
| Teacher model guides students | "BIG TEACHER … teaches" | Yes, conceptually |
| Automated architecture search | "Architecture Search" | Yes, but no space/operators shown |
| Compact students for edge | "Model A/B/C" + Raspberry Pi | Yes |
| Four objectives: accuracy, latency, energy, size | "Evaluate" block lists all four | Yes, in intent |
| Multi-objective optimization | "Multi-objective optimizer" | Yes, but a black box |
| Real hardware measurement | "Raspberry Pi → REAL measurements" | Yes, but only one board and no protocol |
| Feedback into search | "Feed results back into search" | Yes, but undefined |

### What does not fit

**A1. "Adaptive" is absent.**
The title is *Adaptive Teacher-Guided Multi-Objective NAS*. The diagram says "train with teacher guidance" — a single, generic KD step. There is no box for the adaptive mechanism: no capacity signal, no alpha/T schedule, no controller, no per-candidate adaptation, no logged adaptation variable. This is the single biggest mismatch. If you show this diagram in a paper, a reviewer will ask: "Where is the adaptive part?" You need an explicit block:

```
candidate config --> capacity proxy c --> adaptive KD policy --> alpha(c), T(c)
```

and a line showing that the policy is applied per candidate and logged.

**A2. Energy is in the loop but not measurable.**
The diagram lists "Energy" next to accuracy and latency. The book's own protocol says energy requires an external power instrument and must be `not_measured` otherwise. If you do not have a meter, the architecture promises a four-objective optimizer that cannot actually optimize one of its objectives. That is a credibility risk. Either:
- add a measurement instrument (INA219/INA260, smart plug, board telemetry) and a protocol, or
- remove energy from the inner loop and report it as an unmet evaluation objective, optimizing three measured objectives (accuracy, latency, size).

Do not infer energy from latency or FLOPs, and do not put a fake energy column in the paper.

**A3. The board is in the inner loop.**
"Raspberry Pi → REAL measurements → Feed results back into search" implies every candidate is measured on the board. That is infeasible: a search with 20–40 candidates × 10+ generations would require hundreds of board measurements, each with export, warm-up, and thermal stabilization. The board becomes the bottleneck, and the search cost is dominated by deployment.

A practical design is **two-level**:
- inner loop: train candidates, evaluate validation accuracy + proxy cost (params, FLOPs, desktop/GPU latency);
- outer loop: take the top-k candidates, export to ONNX, measure on the board, fit a calibration model, re-rank the front, and optionally run one more generation with the calibrated cost.

This preserves "real measurements feed back" without pretending the board can be in every iteration.

**A4. No validation/test separation.**
The diagram has one "Evaluate" block. It does not distinguish validation accuracy (used for search and selection) from test accuracy (used once, after freezing). This is the most common way student projects accidentally leak the test set. Add explicit labels:
- candidate evaluation = validation only;
- final selected model = one test evaluation after freezing.

**A5. No baselines or ablations.**
A paper needs lanes for:
- label-only student (no KD),
- fixed-KD student,
- random search,
- accuracy-only selection,
- the proposed adaptive + multi-objective pipeline.
The diagram shows only the proposed path. Without baselines, the reader cannot tell what caused the improvement.

**A6. No search space or operators.**
"Architecture Search" is a black box. The reader cannot tell whether it is DARTS, random search, evolution, or a fixed list. The problem statement and the professor's requirement #2 demand a precise description: depth, channels, kernel, operation, validity rules, population size, generations, crossover/mutation, evaluation budget. Add a search-space block and an operator block.

**A7. No NSGA-II detail.**
"Multi-objective optimizer" could be a weighted sum, a Pareto sort, or NSGA-II. If it is NSGA-II, show non-dominated sorting, crowding distance, tournament selection, crossover, mutation, and elitist replacement. If it is only a Pareto archive, call it **Pareto-based candidate selection** and do not claim NSGA-II. The professor explicitly flags this.

**A8. No teacher-quality check.**
The teacher is drawn as a given. The recommended ResNet-18 checkpoint is 94.98% on CIFAR-10; the base paper's ResNet-50 teacher is 95.54%. A weak teacher limits KD gains. Add a teacher-evaluation block and a decision: if the teacher is below a threshold, use a stronger teacher or report the limitation.

**A9. No failure handling.**
Invalid configs, OOM, diverged training, and unsupported ONNX ops are normal in a search. The diagram has no "reject/log" path. Add a validation gate before training and a failure record in the candidate log.

**A10. No reproducibility artifacts.**
No config hash, seed, git commit, environment lock, raw JSON, or checkpoint policy. For a paper, these are not optional.

---

## 3. Is it an improvement over the base paper?

### Yes, on three axes — in intent

| Axis | Base paper | This architecture | Is it a real improvement? |
|---|---|---|---|
| Objective scope | Accuracy only; params/FLOPs reported after search | Accuracy + latency + size (+ energy) in a multi-objective loop | Yes, if the costs are measured and used in selection |
| KD policy | Fixed `λ1`, `λ2`, `T` per dataset | "Adaptive teacher guidance" | Yes, if the adaptation is defined and ablated |
| Hardware evidence | Post-hoc FPS on TX2/Pi | Board measurements fed back into search | Yes, if real board data is collected and the feedback is defined |

### No, on two axes — as drawn

**B1. Search efficiency.**
The base paper uses a single DARTS supernet; this architecture uses an evolutionary loop that trains candidates from scratch. That is much more expensive. The base paper does not report search cost, so you cannot claim to be "more efficient." You can claim to be "more suitable for multi-objective search" and "more robust to discrete hardware metrics," but you must report wall-clock/candidate-training cost and compare at an equal budget.

**B2. Direct comparability.**
The base paper's search space is cell-based DARTS; this architecture's space is a discrete depth/width/kernel/op space. The final models are not directly comparable. To claim an improvement over the base paper, you need either:
- a comparison at matched parameter/FLOP budgets (e.g., your best student at ~0.18 M / ~35 M FLOPs vs their 94.55%), or
- a reimplementation of their method in your space (expensive), or
- a clear scope statement: "we compare operating points, not search algorithms."

### The honest positioning

The architecture is **not** an improvement because it draws more boxes. It is an improvement if the experiments show:

1. **Adaptive KD changes the front.** At matched architecture/seed/budget, capacity-conditioned KD gives better small-candidate accuracy or a better front than fixed KD. (This is the mechanism contribution.)
2. **Multi-objective search beats the alternatives.** At equal candidate-training budget, NSGA-II gives a better hypervolume / better accuracy at a latency cap than random search or accuracy-only selection. (This is the method contribution.)
3. **Board measurements matter.** Proxy latency misranks models; a small board calibration set changes the selected model. (This is the deployment contribution, optional.)

Without (1) and (2), the paper is "we combined KD and NSGA-II," which is not enough.

---

## 4. Recommended revised architecture

```
                    ┌─────────────────────────────────────────────┐
                    │  DEVICE PROFILE / CONSTRAINTS               │
                    │  board, runtime, batch=1, latency cap,      │
                    │  size cap, params/FLOPs cap, energy meter?  │
                    └──────────────────────┬──────────────────────┘
                                           │
                                           v
┌──────────────────────────────────────────────────────────────────────────┐
│  OUTER LOOP: search budget, seeds, stopping rule                         │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  INNER LOOP: NSGA-II                                               │  │
│  │                                                                    │  │
│  │  population init ──> candidate configs ──> validity gate           │  │
│  │        ^                                      │                    │  │
│  │        │                                      v                    │  │
│  │        │                          ┌──────────────────────────┐     │  │
│  │        │                          │ train from scratch       │     │  │
│  │        │                          │ CE + adaptive KD         │     │  │
│  │        │                          │ (alpha(c), T)            │     │  │
│  │        │                          └────────────┬─────────────┘     │  │
│  │        │                                       v                   │  │
│  │        │                          validation accuracy              │  │
│  │        │                          params, FLOPs, size             │  │
│  │        │                          proxy latency (desktop/GPU)     │  │
│  │        │                                       │                   │  │
│  │        │                                       v                   │  │
│  │        │                          non-dominated sort               │  │
│  │        │                          crowding distance                │  │
│  │        │                                       │                   │  │
│  │        └──────── tournament / crossover / mutation <──────────────┘  │
│  │                                                                    │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                           │                              │
│                                           v                              │
│                              Pareto archive (validation)                 │
│                                           │                              │
│                                           v                              │
│                         top-k retrain (full budget, seeds)               │
│                                           │                              │
│                                           v                              │
│                         ONNX export + numerical check                    │
│                                           │                              │
│                                           v                              │
│                         BOARD MEASUREMENT (latency, energy)              │
│                                           │                              │
│                                           v                              │
│                    calibration / re-rank (one feedback iteration)        │
│                                           │                              │
│                                           v                              │
│                    FINAL TEST (once, frozen selection)                   │
│                                           │                              │
│                                           v                              │
│                    Pareto plot + selected operating points               │
└──────────────────────────────────────────────────────────────────────────┘
```

### Key changes from the current diagram

1. **Separate inner and outer loops.** Inner = training/search with proxy costs. Outer = board measurement/calibration.
2. **Make "adaptive" explicit.** A block that computes the capacity proxy and sets `alpha(c)` and `T`; log both per candidate/epoch.
3. **Add the search space and operators.** Depth, channels, kernel, operation; validity gate; tournament, crossover, mutation, elitist replacement.
4. **Add baselines.** Run the same inner loop with random search, fixed KD, no KD, and accuracy-only selection.
5. **Separate validation and test.** Search/selection on validation; test once after freezing.
6. **Make energy conditional.** If no meter, optimize accuracy/latency/size and mark energy `not_measured`.
7. **Add failure handling.** Invalid config, OOM, divergence, unsupported export → log and reject, not silently drop.

---

## 5. Objective design

### Recommended objective set

| Objective | Direction | How measured | Role |
|---|---|---|---|
| Validation accuracy | Maximize | Held-out validation split | Primary quality |
| Latency | Minimize | Batch-1, warm-up, median/p95, declared device/runtime | Primary edge cost |
| Model size | Minimize | Serialized artifact bytes (state_dict or ONNX; state which) | Primary memory/storage cost |
| Parameters | Minimize | Count of learned scalars | Constraint or secondary objective |
| FLOPs/MACs | Minimize | Declared counter, 32×32 input, conv+linear | Constraint or secondary objective |
| Peak RAM | Minimize | Runtime measurement | Secondary, if available |
| Energy | Minimize | External instrument, J/request | Only if measured |

**Recommendation:** use **three primary objectives** (accuracy, latency, size) and treat params/FLOPs/RAM as constraints or reported metrics. Add energy as a fourth objective only if you have a meter. Reasons:
- Five objectives cause many-objective degradation: most of the population becomes non-dominated, crowding distance loses selection pressure, and the front is hard to visualize/interpret.
- Reviewers want a clear, defensible front, not a 5-D cloud.
- Params and FLOPs are highly correlated with size and latency; including all of them is redundant.

If the problem statement insists on four objectives, define energy as a **constraint with a measured value** or as a **reported objective with `not_measured`**. Do not silently substitute a proxy and call it energy.

### Selection rule

Do not select `max(accuracy)` from the Pareto archive (the current book code does this). Predeclare one of:
- **Hard constraints:** latency ≤ L, size ≤ S, params ≤ P; then choose the most accurate feasible model.
- **Knee point:** the point with the best trade-off (e.g., maximum distance to the line between the extreme points, or the point with the largest marginal accuracy gain per ms).
- **Device profile:** weights or constraints for a specific application (camera vs offline analysis).
- **Multiple operating points:** report 3–5 models along the front, not one winner.

Report the rule before seeing the test set. If no candidate is feasible, report that; do not relax the constraints after the fact.

---

## 6. NSGA-II implementation requirements

If you call it NSGA-II, implement or use:

1. **Population initialization:** random legal configs, no duplicates; size 20–40.
2. **Evaluation:** train each candidate under the same budget; record val accuracy, latency, size, params, FLOPs, seed, alpha, history.
3. **Non-dominated sorting:** fast sort into fronts (the `nsga-2.py` implementation is a reasonable start).
4. **Crowding distance:** per front, per objective; boundary points get infinity.
5. **Selection:** binary tournament on (rank, crowding).
6. **Crossover:** uniform crossover on config fields (or SBX for numeric fields); probability 0.8–0.9.
7. **Mutation:** mutate one or more fields with probability 1/n_fields; keep configs legal.
8. **Replacement:** elitist (μ+λ): combine parents and children, sort, keep the best N by rank/crowding.
9. **Stopping:** fixed generations or evaluation budget; report both.
10. **Equal-budget baseline:** random search with the same number of candidate trainings and the same epochs. This is the key comparison; without it, NSGA-II may look better only because it trained more models.

If you use `pymoo`, document the operators and settings; do not treat the library as a black box.

---

## 7. Adaptive KD design

### What the book currently proposes

```
q = depth * width^2
c = (q - q_min) / (q_max - q_min)
alpha = 0.2 + 0.6 * c
loss = alpha * CE + (1 - alpha) * T^2 * KL
```

So the smallest candidate gets `alpha=0.2` (KD weight 0.8), the largest gets `alpha=0.8` (KD weight 0.2).

### Problems with this as the final mechanism

1. **It is static, not dynamic.** `alpha` is a fixed function of the architecture; it does not change during training or react to teacher-student disagreement. Calling it "adaptive" is defensible only if you define adaptation as "candidate-conditioned." A reviewer may say it is a fixed schedule.
2. **The capacity proxy is crude.** `depth * width²` ignores kernel size, operation type, and the classifier; two architectures with the same proxy can have very different parameter counts/FLOPs. Use actual parameter count or FLOPs (log-scaled) as the proxy, or report both.
3. **The direction is a hypothesis.** Small students may benefit from stronger KD, but too-strong KD can overwhelm them; the literature on capacity gap is mixed. You need the reversed mapping as a control.
4. **It ignores teacher quality.** If the teacher is only 94.98%, stronger KD may transfer miscalibration. Evaluate the teacher first.

### Recommended ablation set

| Variant | CE weight | KD weight | Purpose |
|---|---:|---:|---|
| No KD | 1.0 | 0.0 | Label-only baseline |
| Fixed KD | 0.5 | 0.5 | Standard KD baseline |
| Capacity-adaptive | `0.2 + 0.6c` | `0.8 - 0.6c` | Proposed static adaptation |
| Reversed | `0.8 - 0.6c` | `0.2 + 0.6c` | Direction control |
| Dynamic (optional) | schedule | schedule | E.g., `alpha(t)` based on KL/CE ratio or validation plateau |

Hold the architecture, data, seed, optimizer, epochs, and `T` fixed across variants. Run 3 seeds. Report mean ± std and the candidate-level gain vs capacity. If the adaptive variant does not beat fixed KD, report that; a negative result is still a contribution if the experiment is clean.

### Terminology

- If `alpha` depends only on the architecture: call it **capacity-conditioned KD** (precise) and explain that it is a static policy.
- If `alpha` changes during training in response to a signal: call it **adaptive KD** and define the signal.
- Do not call a fixed formula "dynamic" or "self-adaptive" without evidence.

---

## 8. Experiment matrix

This is the minimum set for a credible paper. Each row is a controlled comparison; do not change several factors at once.

| ID | Question | Comparison | Hold fixed | Primary metric | Minimum seeds |
|---|---|---|---|---|---|
| E0 | Is the teacher good enough? | ResNet-18 vs (optional) ResNet-50/WRN | Data, preprocessing, eval protocol | Test accuracy; teacher logits/calibration | 1 (eval) |
| E1 | Does KD help at a fixed architecture? | CE vs fixed KD vs adaptive vs reversed | Architecture, data, seed, epochs, optimizer, T | Val accuracy, macro F1 | 3 |
| E2 | Does adaptive KD change the front? | Fixed KD vs adaptive vs reversed, full search | Search space, budget, seeds, selection rule | Hypervolume, best accuracy at latency cap | 3 |
| E3 | Does NSGA-II beat random search? | NSGA-II vs random, equal candidate budget | Space, epochs, seeds, objectives | Hypervolume, IGD, best feasible accuracy | 3 |
| E4 | Does multi-objective selection beat accuracy-only? | Pareto/constrained vs max-accuracy, same candidate pool | Candidate records, test protocol | Feasible accuracy at latency/size cap | 3 |
| E5 | How does it compare to the base paper? | Best student at ~0.18 M / ~35 M FLOPs vs 94.55% | Params/FLOPs, training budget as close as possible | Accuracy gap, params, FLOPs | 3 |
| E6 | Does board measurement change the ranking? | Proxy vs board latency; top-k re-rank | Same checkpoints, input, runtime | Spearman rank correlation; selected model | 1–3 |
| E7 | What does each component cost? | Search wall-clock, teacher time, candidate time, measurement time | — | GPU-hours, candidate count | 1 |

**Ablation logic:** E1 isolates KD; E2 isolates adaptation; E3 isolates the search algorithm; E4 isolates the selection rule; E6 isolates the measurement. Do not report a single "full pipeline vs baseline" comparison and attribute the gain to everything at once.

---

## 9. Risks and go/no-go gates

| Risk | Why it matters | Gate before full experiments |
|---|---|---|
| Search space too small | Current max ~66 K params / 15.6 M FLOPs vs base paper 0.18 M / 34.9 M; cannot match the comparison | Widen to at least `[48, 96, 192]` or add a width multiplier; audit params/FLOPs for every legal config |
| Teacher too weak | ResNet-18 is 94.98%; KD gains may be small | Evaluate teacher; if <95%, consider a stronger teacher or report the limitation |
| Compute | No GPU; full search × 3 seeds is heavy | One search run fits a single A100 session; use subsets for search, full data for retrain |
| Energy not measurable | Four-objective claim collapses to three | Decide scope: meter or `not_measured`; do not fake a column |
| No board | "Edge" claim is a proxy | Borrow/remote Pi, or label the work as a local simulation |
| Novelty | KD + NAS is prior art | E1/E2 show a real adaptive gain; otherwise pivot to multi-objective + edge evidence |
| Test leakage | Invalidates the paper | Freeze test; one evaluation; log the selection rule before test |
| Search cost | NSGA-II from scratch is expensive | Report GPU-hours; compare at equal budget; do not claim efficiency over DARTS |

---

## 10. Verdict

**Does it suit the problem statement?** Yes, in scope and intent. It covers the teacher, the search, the candidates, KD, the four objectives, the board, and the feedback loop.

**Is it an improvement over the base paper?** Potentially yes, on three axes: multi-objective selection, adaptive KD, and measured hardware feedback. But the diagram does not yet specify any of the three mechanisms, and the current code does not implement them. As drawn, it is a **generic teacher-guided NAS pipeline**, not the "adaptive" system in the title.

**What to change before you show it to your professor:**
1. Add the adaptive KD block with a concrete formula and a capacity signal.
2. Split the inner (proxy) loop from the outer (board) loop.
3. Add validation/test separation and the selection rule.
4. Add baseline and ablation lanes.
5. Add the search space, NSGA-II operators, and failure handling.
6. Make energy conditional on a real measurement.

With those changes, the architecture becomes a defensible research design. Without them, it is a good whiteboard sketch that will invite the question: "Where is the adaptive part, and how do you know it helped?"
