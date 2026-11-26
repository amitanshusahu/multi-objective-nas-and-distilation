# ResNet-50 Teachers on CIFAR-10 / CIFAR-100 — Results

Trained from scratch on Modal A100-40GB (`NVIDIA A100-SXM4-40GB`), workspace
`amitanshusahu`, profile `amitanshusahu`, 2026-11-26.
Code: `train_resnet50_cifar.py` (unchanged recipe) driven by `modal_train.py`
(app `cifar-resnet50-teacher`, deployed; runs spawned via `launch_remote.py`).

## Accuracy (official 10k test set, EMA weights)

| Dataset | Standard | + h-flip TTA | Target (TTA) | Base paper (Shen 2022) |
|---|---:|---:|---:|---:|
| CIFAR-10  | 96.95% | **97.08%** | >= 97.0 | 95.54% |
| CIFAR-100 | 84.29% | **84.72%** | >= 83.0 | 78.29% |

Independently re-verified from the shipped `best_fp16.pt` files on a separate
A100 container (`verify_artifacts.py`): CIFAR-10 96.94% / 97.09% TTA,
CIFAR-100 84.30% / 84.70% TTA. fp16 rounding costs 0.01-0.02 pt versus fp32.

In-sample teacher accuracy on the 50k train split (expected to be high, used as
KD soft targets only, never as a generalization number):
CIFAR-10 99.87%, CIFAR-100 99.46%.

No 99% claim is made for either dataset; a single standard ResNet-50 does not
reach it.

## Model size / cost of a forward pass

| Dataset | Params | Forward FLOPs @1x3x32x32 | fp32 ckpt | fp16 ckpt |
|---|---:|---:|---:|---:|
| CIFAR-10  | 23,520,842 | 2.596 GFLOPs (1.298 GMACs) | 90.01 MB | 45.06 MB |
| CIFAR-100 | 23,705,252 | 2.596 GFLOPs (1.298 GMACs) | 90.72 MB | 45.41 MB |

## Timing (seconds, measured inside the training script)

| Phase | CIFAR-10 (200 ep) | CIFAR-100 (250 ep) |
|---|---:|---:|
| Training loop (all epochs) | 3224.3 | 3948.2 |
| Per-epoch evals (raw + EMA, every epoch) | 615.6 | 762.1 |
| Checkpoint writes (best.pt + last.pt) | 32.3 | 37.9 |
| Final eval (standard + TTA) | 4.2 | 4.1 |
| Logits export (train 50k + test 10k) | 10.1 | 9.9 |
| Total wall (script) | 3888.5 (64.8 min) | 4764.4 (79.4 min) |

Per-epoch wall time: 18.5-20 s (CIFAR-10), 18.2-20.2 s (CIFAR-100).
Effective throughput including eval: ~770 img/s train + ~2000 img/s eval.

## Compute and cost

- A100 hours, real training script wall: 1.080 h (CIFAR-10) + 1.323 h (CIFAR-100)
  = 2.404 h. Including container start and post-training verification passes:
  ~1.105 h + ~1.348 h = **2.454 A100-hours** (both runs executed concurrently).
- Estimated cost of the two successful runs: GPU $5.15 + CPU (8 cores) + 32 GiB
  memory = **~$6.71** at $2.10/A100-h, $0.0473/core-h, $0.008/GiB-h.
- Actual workspace metering for the whole session (including the A100 billing
  smoke test, two aborted early runs, the CPU data-prep job and the verification
  run): **$7.45 metered, fully covered by credits, $0.00 billed**.

## Artifacts

Local (`src/experiments/teacher/artifacts/`), MD5-verified byte-identical to
the volume copies (checked after the download, and again by re-evaluating the
files from the volume):

```
cifar10/  best.pt                 94,384,614  78b1ff2fc09b1a6facefb3fb8ca1dad0
          best_fp16.pt            47,249,850  8262a251caf8693329f3f6efaaf1fbe0
          teacher_train_logits.pt  1,401,830  745d8e2b08d93198378ed025ae9a1b3b
          teacher_test_logits.pt     281,824  d5b55f5a9d101ecb79904b567ff947b2
          final_metrics.json             266
          timing.json                    550
          history.json                65,809
          model_stats.json               530
          logits_manifest.json           365
          run_config.json              1,251
cifar100/ best.pt                 95,123,814  c282b7919e5083b6cad21089cda12e50
          best_fp16.pt            47,620,154  721cbd2a139085c4bdb6d8ca53b00276
          teacher_train_logits.pt 10,403,046  da9f69f12391f9049af8066212dde1c8
          teacher_test_logits.pt   2,083,040  f74e8efd13c9a5dbb94160494263510c
          final_metrics.json             269
          timing.json                    559
          history.json                82,443
          model_stats.json               531
          logits_manifest.json           371
          run_config.json              2,551
```

Volume `cifar-resnet50-teacher` (workspace `amitanshusahu`) still holds the same
files plus `last.pt`. Everything except `last.pt` is now local; `last.pt`
(~190 MB per dataset) only matters for resuming training.

Modal state after the runs: the deployed app was stopped
(`modal app stop ap-gRwmlDaojbh6W2np4yCVXD -y --profile amitanshusahu`), no apps
and no containers remain. Only idle volume storage is left: `cifar-data-cache`
(~0.7 GiB: two tars plus extracted copies) and `cifar-resnet50-teacher`
(~0.7 GiB), about $0.13/month at $0.09/GiB-month. To drop them too:

```bash
modal volume delete cifar-data-cache --profile amitanshusahu -y
modal volume delete cifar-resnet50-teacher --profile amitanshusahu -y
```

Logits tensors: CIFAR-10 `(50000, 10)` / `(10000, 10)` fp16; CIFAR-100
`(50000, 100)` / `(10000, 100)` fp16. Each file is a dict with `logits`,
`labels`, `classes`, `dataset`, `split`, `normalization`.

## Recipe actually used

Unchanged `train_resnet50_cifar.py`: CIFAR stem (3x3 s1, no maxpool),
SGD+Nesterov (lr 0.1, wd 5e-4), 5-epoch warmup + cosine, batch 128, RandAugment
(2, 9), random crop/flip, random erasing p=0.25, CutMix alpha 1.0, label
smoothing 0.1, EMA 0.999, AMP, grad clip 5.0, h-flip TTA. Seed 1,
`--save-every 20`, `--data-url-base https://storage.googleapis.com/tensorflow/tf-keras-datasets`.

Both targets are met, so no epoch extension was needed.
