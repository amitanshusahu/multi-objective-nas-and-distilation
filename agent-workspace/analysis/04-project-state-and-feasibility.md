# Project State and Feasibility Audit

**Scope:** what is actually implemented, what is mock, what is missing, and whether the full experiment is feasible on this machine.
**No files outside `agent-workspace/` were modified.**

---

## 1. Repository state

```
collage-stuff/
├── docs/
│   ├── Problem Statement.md
│   ├── Architecture or Project Loop.md
│   ├── Intro.md                  (duplicate of ml-book/summary.md)
│   └── ml-book/                  (5 projects, 15,114 words, 1,283 lines of Python)
├── src/
│   └── experiments/
│       ├── distilation/
│       │   └── distil.py         (0 bytes — empty)
│       └── multi-objective-neural-arch-search/
│           ├── model_evaluations.json   (mock data, 12 records)
│           ├── nsga-2.py                (ranker only, 159 lines)
│           └── simple.py                (interactive constraint selector, 168 lines)
├── data/
│   └── cifar-10-python.tar.gz    (163 MB, present)
├── minor-distilation-base-paper.pdf
├── notes/
│   ├── confusion-matrix.md
│   ├── explanation.md
│   └── project-knowledge-acquire-chat.html
└── agent-workspace/              (analysis reports)
```

**Git:** one commit (`1e754d0 init`). `distil.py` is staged as an empty file; the NSGA files were moved from `src/multi-objective-neural-arch-search/` to `src/experiments/...`; the base paper PDF is untracked. There is no experiment code beyond the mock selector.

---

## 2. What is real vs mock vs missing

| Item | Status | Notes |
|---|---|---|
| Base paper PDF | Real | Extracted and analyzed in `01-base-paper-analysis.md` |
| CIFAR-10 archive | Real | 163 MB tar.gz; not yet extracted/verified |
| ml-book code | Real | 1,283 lines; runnable on CPU for tiny budgets, except the P5 plotting bug |
| `model_evaluations.json` | **Mock** | `"mock_data": true`; warning says all measurements are invented |
| Professor update figures | **Mock** | Same 12 records; used only to test the selector |
| `nsga-2.py` | Real code, **not a search** | Non-dominated sort + crowding over fixed JSON; no training/evolution |
| `simple.py` | Real code, **not a search** | Interactive constraint selector over the fixed JSON |
| `distil.py` (src) | **Empty** | No distillation implementation in `src/` |
| Teacher loader (ResNet-18) | **Missing** | No code for `edadaltocg/resnet18_cifar10` |
| Model factory for CIFAR | **Partial** | Book P5 has a simple one; user's channel-list space is not implemented |
| FLOPs counter | **Missing** | Book reports params/bytes only |
| Full NSGA-II loop | **Missing** | No population init/selection/crossover/replacement in `src/` |
| Multi-seed runner | **Missing** | No aggregation or variance script |
| Precision/recall/F1 for P5 | **Missing** | P1 has macro P/R; P5 accuracy only |
| ONNX/TensorRT export | **Missing** | Book discusses it; no code |
| Board measurement | **Missing** | No Pi/Jetson code or hardware |
| Energy measurement | **Missing** | Book always writes `not_measured` |
| Literature review | **Missing** | 9 book references, mostly 2015–2019 |

**Bottom line:** the project is at the **"scaffold + mock demo"** stage. It is not at the "experiments" stage. The professor's update is honest about this ("distillation not run yet", "evaluation mocked for now"), but the repo has less than the update implies: there is no distillation script at all, and the "NSGA-II trial" is a ranking of mock records, not a search.

---

## 3. Environment audit

| Item | Value | Implication |
|---|---|---|
| OS | Linux 6.8.0-147-generic | Fine |
| CPU | 12 logical cores | CPU training possible for tiny runs only |
| RAM | 15 GB total, ~11 GB available | Enough for small CIFAR CNNs; not for large batch/resNet training |
| Disk | 83 GB free on `/` | Enough for CIFAR + checkpoints |
| GPU | **No NVIDIA GPU** (`nvidia-smi` absent) | Full CIFAR search is not practical locally |
| `python3` | Hermes venv, **no torch** | Need a project venv with torch/torchvision |
| `/usr/bin/python3.12` | **no torch** | Same |
| CIFAR data | tar.gz present | Extract/verify; or let torchvision download |
| Book requirements | `torch==2.5.1`, `torchvision==0.20.1`, `numpy==1.26.4`, `matplotlib==3.9.2` | Pinned, but missing `timm`, `detectors`, `thop`/`fvcore`, `onnx`, `onnxruntime`, `pandas` |

**Action:** create a Python 3.11 venv and install the book requirements plus:
```
timm
detectors
thop        # or fvcore / ptflops
onnx
onnxruntime
pandas
```
Record the exact versions in a lockfile. Do not install into the Hermes venv.

---

## 4. Bugs and methodological issues found

### 4.1 Critical: P5 `run_search.py` crashes before saving results
`plt` is used at lines 341 and 352 but never imported. The script trains all candidates, then raises `NameError` at the plotting step, before `results.json` is written at line 372. You lose the structured results. Fix: `import matplotlib.pyplot as plt`, or wrap plotting in `try/except` and save JSON first.

### 4.2 Final selection is accuracy-only
`run_search.py` line 332: `selected = max(archive, key=lambda item: item["accuracy"])`. The Pareto archive is built but then ignored for selection. This is not multi-objective selection. Use a constraint, knee point, or device profile; predeclare it.

### 4.3 Objectives are 3, not 4
`run_search.py` uses accuracy, latency, `state_dict_bytes`. Params/FLOPs are logged; energy is `None`. The problem statement says four objectives. Either measure energy or state that it is unmeasured.

### 4.4 Different seed per candidate
`run_search.py`: `seed_all(args.seed + candidate_id + 1)`. `search.py`: `seed_all(args.seed + candidate_id)`. Architecture and seed are confounded. Use the same seed(s) for all candidates.

### 4.5 Search space capacity is too small
Analytical estimates (conv+BN+linear, 32×32, one max-pool per block, FLOPs=2×MACs):

| Config | Params | FLOPs |
|---|---:|---:|
| d3 [16, 32, 64] k3 | 24.5 K | 5.6 M |
| d3 [16, 32, 64] k5 | 66.2 K | 15.6 M |
| d3 [32, 64, 128] k3 | 95.0 K | 20.7 M |
| d3 [48, 96, 192] k3 | 211.6 K | 45.1 M |

Base paper: 0.14–0.25 M params, 25.9–48.5 M FLOPs. The current space maxes out 2–7× below the base paper. Widen the space before claiming a matched comparison.

### 4.6 Mock data is physically inconsistent
A d3 [16, 32, 64] k5 model is ~66 K params = ~0.25 MB fp32; the mock says 4.00 MB. The mock `accuracy_pct` values (70.8–86.5%) are plausible for short training, but they are not measurements. Do not use them in a paper.

### 4.7 `nsga-2.py` overclaims
It prints "NSGA-II multi-objective results" but only ranks a fixed JSON. The professor's requirement #2 explicitly says: if only a fixed set is evaluated, describe it as **Pareto-based candidate selection**, not NSGA-II. Rename the script or implement the full loop.

### 4.8 `distil.py` is empty
No distillation in `src/`. The book's `distill.py` is MNIST-only. Porting to CIFAR + ResNet-18 is new work.

### 4.9 P1–P3 are MNIST
The first three projects use 1-channel 28×28 inputs. CIFAR is 3-channel 32×32. Only P5 is CIFAR. Budget time for the port.

---

## 5. Compute feasibility

**Assumptions (rough, not measured):** a Modal A100-40GB (what the project now uses) or a free T4-class GPU; a 0.05–0.2 M-parameter CNN; CIFAR-10 45k train images; batch 128; 30–50 epochs per candidate; mixed precision off (simpler). Actual times depend on data pipeline, model, and GPU.

### Teacher
- ResNet-18 pretrained: evaluation on 10k test images: seconds to a minute on GPU.
- If you retrain from scratch: 100–300 epochs on CIFAR-10, roughly 1–3 GPU-hours on a T4. The pretrained checkpoint avoids this.

### Candidate training
- Small CNN, 45k images, 30 epochs: roughly 2–5 minutes per candidate on a T4.
- 20 candidates × 5 generations = 100 candidate trainings → 3–8 GPU-hours per search run.
- 3 seeds → 10–25 GPU-hours.
- If you use 20 candidates × 10 generations = 200 trainings → 7–17 GPU-hours per seed; 3 seeds → 20–50 GPU-hours.

### Retraining / final evaluation
- Top 5 candidates × 100 epochs: roughly 1–2 GPU-hours.
- Board measurement: minutes per model, plus setup.

### Total
- A **minimal** paper set (20 candidates × 5 generations, 3 seeds, 30 epochs/candidate): **~10–25 GPU-hours**, plus retraining and measurement.
- A **comfortable** set (40 candidates × 10 generations, 3 seeds, 50 epochs): **~40–100 GPU-hours**.
- At $2.10 per A100-hour the minimal set costs a few dollars; use the A100 for real runs and a CPU/L4 container for smoke tests.
- **CPU-only is 10–20× slower** and not practical for the full search. Use the local CPU for wiring tests only.

**Cost-saving options:**
- Search on a stratified 20k-image subset, then retrain top-k on the full 45k.
- Use 30 epochs for search and 100–200 for final retrain.
- Use a smaller population (16–20) and 5–8 generations; report the budget.
- Cache teacher logits for the training set once (teacher is frozen), so KD training does not re-run the teacher every epoch. This is a big speedup. Memory: 45k × 10 floats = 1.8 MB; trivial. Do this.
- Use `torch.backends.cudnn.benchmark = True` for training (but keep deterministic seeds for reproducibility runs; document the trade-off).

---

## 6. Hardware / energy feasibility

You have **no Raspberry Pi/Jetson and no power meter** in the current environment. The problem statement asks for both. Options:

### Option A — Borrow/remote hardware (best)
- Raspberry Pi 4/5 or Jetson Nano/TX2; SSH access.
- Latency: ONNX Runtime or PyTorch, batch 1, warm-up, 100+ reps, median/p95, record OS/runtime/threads/power mode.
- Energy: INA219/INA260 inline meter or a calibrated smart plug; measure a sustained workload, subtract idle, report J/request. This is the only way to claim the fourth objective.

### Option B — Scope down (recommended if no hardware)
- Optimize **three measured objectives**: accuracy, latency (desktop-GPU proxy), size.
- Report params, FLOPs, RAM as secondary metrics.
- Mark energy and board latency as `not_measured`; explain why.
- Call the work "latency-aware" or "resource-aware," not "energy-aware" or "edge-validated."
- This is honest and still publishable as a simulation/benchmark study, but it is a weaker edge paper. Discuss with your professor before committing.

### Option C — Proxy only (weakest)
- Use desktop-GPU latency as the only latency number.
- Do not call it Raspberry Pi/Jetson latency.
- Do not infer energy from latency or FLOPs.
- This will likely draw reviewer objections for an "edge intelligence" paper.

**Recommendation:** Option B now; upgrade to A if you can borrow a board. Do not promise four objectives in the abstract until you have a meter.

---

## 7. Go/no-go gates

Do not start the full search until all of these pass:

1. **Teacher gate:** pretrained ResNet-18 loads, class order matches CIFAR-10, validation accuracy is ~94–95%, test evaluated once. If it is much lower, fix preprocessing before KD.
2. **KD gate:** at a fixed architecture, 3 seeds, CE vs fixed KD; KD is not worse on average, and the loss components are logged correctly (`T²`, `batchmean`, frozen teacher).
3. **Space gate:** every legal config builds; params/FLOPs are audited; the space covers at least 0.05–0.25 M params and 10–50 M FLOPs; invalid configs are rejected with a reason.
4. **Search gate:** full NSGA-II (or pymoo) runs on a tiny budget; dominance/crowding unit tests pass; `results.json` is written even if plotting fails; equal-budget random baseline runs.
5. **Selection gate:** the selection rule is predeclared; test is untouched; one final evaluation.
6. **Hardware gate:** board available and protocol written, or energy/board scope explicitly downgraded.
7. **Reproducibility gate:** seeds, config, git commit, package versions, raw JSON, and commands are saved.

If any gate fails, fix it before scaling. A full search with a broken gate produces numbers you cannot defend.

---

## 8. Immediate work items (in order)

1. **Fix the P5 plotting bug** (`import matplotlib.pyplot as plt`, or save JSON before plotting).
2. **Fix the seed policy** (same seed(s) per candidate; multi-seed runner).
3. **Fix the selection rule** (constraint/knee, not `max(accuracy)`).
4. **Implement the CIFAR model factory** with a channel list and a validity gate; audit params/FLOPs.
5. **Implement the ResNet-18 teacher loader** (timm/detectors), evaluation, and frozen inference.
6. **Implement the KD training path** for CIFAR (CE, fixed KD, adaptive KD, reversed; log alpha/CE/KL/T).
7. **Implement FLOPs + macro P/R/F1 + confusion matrix.**
8. **Implement full NSGA-II or integrate pymoo**, with equal-budget random baseline.
9. **Implement the multi-seed runner and aggregation** (mean ± std, JSON/CSV).
10. **Decide the energy/board scope** with your professor.
11. **Do the 2020–2025 literature review**; write the related-work table.
12. **Run the gates**; then the experiment matrix.

---

## 9. Verdict

The project has a **good conceptual scaffold** and an **honest book**, but the repo is not yet an experiment. The three biggest risks are:

1. **Search-space capacity** — the current space cannot reach the base paper's operating point.
2. **Teacher quality** — ResNet-18 at 94.98% may yield small KD gains; the base paper's 94.55% student is a high bar.
3. **Hardware/energy** — no board or meter; the four-objective claim is not currently supportable.

None of these is fatal. They are scope and design decisions that should be made **before** running the full search. The next best move is a short, disciplined pilot: teacher eval → fixed-architecture KD (CE vs KD) → param/FLOP audit → one tiny NSGA-II run with random baseline. If those four pass, the full experiment is worth the compute.
