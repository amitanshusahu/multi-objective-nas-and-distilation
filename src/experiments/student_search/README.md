# Student Search — Budget-Scoped NSGA-II

Discrete student search over compact CNNs on CIFAR-10/100, trained with
capacity-conditioned knowledge distillation from the cached ResNet-50 teachers.

## Why this package exists

The base paper uses a DARTS-style continuous supernet and reports no candidate
count or search cost. This package makes the search budget explicit:

- **~100–150 legal student configs** (depth, channels, kernel, regular/depthwise, SE).
- **50 candidates per method** in the pilot (50 NSGA-II + 50 random).
- **20 epochs** per candidate for search; finalists are retrained longer.
- **Three objectives:** validation accuracy ↑, CPU latency proxy ↓, model size ↓.
- **Energy is not measured** and is not claimed.

## Layout

| File | Purpose |
|---|---|
| `search_space.py` | Student CNN, parameter/FLOP/size profiling, valid config enumeration, adaptive-alpha formula |
| `data.py` | Fixed 45k/5k train/val split, CIFAR loaders, cached teacher logits |
| `kd.py` | `alpha * CE + (1-alpha) * T² * KL` |
| `metrics.py` | Accuracy and macro P/R/F1 without scikit-learn |
| `nsga2.py` | Non-dominated sort, crowding distance, tournament, elitist replacement |
| `run_search.py` | Candidate training, latency proxy, NSGA-II/random loops, result JSON |
| `modal_search.py` | Modal A100 entry point; mounts data/teacher/student volumes |

## Data and teacher paths (Modal volumes)

| Mount | Volume | Path |
|---|---|---|
| `/data` | `cifar-data-cache` | `/data/cifar/cifar-10-batches-py`, `/data/cifar/cifar-100-python` |
| `/teacher` | `cifar-resnet50-teacher` | `/teacher/<dataset>/<dataset>_a100/teacher_{train,test}_logits.pt` |
| `/checkpoints` | `cifar-student-search` | `/checkpoints/<dataset>/<method>_<run>/` |

Teacher facts from `final_metrics.json` / `model_stats.json`:

| Dataset | Standard | TTA | Params |
|---|---:|---:|---:|
| CIFAR-10 | 96.95% | 97.08% | 23.52 M |
| CIFAR-100 | 84.29% | 84.72% | 23.71 M |

Teacher logits are cached; the teacher is never run during student training.

## Smoke test (cheap)

```bash
.venv/bin/modal run src/experiments/student_search/modal_search.py \
  --dataset cifar10 --method nsga2 \
  --candidates 2 --population 2 --generations 1 \
  --epochs 1 --train-limit 512 --val-limit 256 \
  --output-name smoke --max-minutes 10
```

## CIFAR-10 pilot (50 + 50)

```bash
# NSGA-II: 10 population x 5 generations = 50 candidates, 20 epochs
.venv/bin/modal run src/experiments/student_search/modal_search.py \
  --dataset cifar10 --method nsga2 \
  --candidates 50 --population 10 --generations 5 \
  --epochs 20 --seed 1 --output-name pilot \
  --max-minutes 90

# Equal-budget random baseline
.venv/bin/modal run src/experiments/student_search/modal_search.py \
  --dataset cifar10 --method random \
  --candidates 50 --epochs 20 --seed 1 \
  --output-name pilot --max-minutes 90
```

## Outputs

`/checkpoints/<dataset>/<method>_<run>/` contains:

- `candidates.json` — every candidate, metrics, history, failure reason.
- `pareto.json` — non-dominated candidates.
- `summary.json` — best accuracy, feasible best, Pareto size, latency/size ranges.
- `search_space.json` — every valid config and its params/FLOPs/size.
- `search_config.json` — exact hyperparameters and seed.
- `split_indices.json` — the 45k/5k split used.

The terminal prints `SEARCH_SUMMARY {...}` and a `PARETO_FRONT` table.

## Rules

1. Selection uses **validation only**. The test split is not touched in
   `run_search.py`; finalists are retrained and tested in a separate step.
2. A failed candidate is recorded with `failed: true` and an error string; it is
   not silently dropped.
3. `alpha = 0.65 + 0.25 * capacity_fraction` (T=10), so smaller students get
   slightly stronger KD while large students stay near the base paper's α=0.8.
4. CPU latency is a **proxy**; top-k models must be exported to ONNX and timed on
   the phone before making edge claims.
