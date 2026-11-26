# Teacher: ResNet-50 on CIFAR-10 / CIFAR-100

Trained from scratch, one model per dataset, to serve as the KD teacher for the
NAS experiments. Full numbers, timings and checksums: [`artifacts/SUMMARY.md`](artifacts/SUMMARY.md).

| Dataset | Epochs | Standard | + h-flip TTA | Base paper (Shen 2022) |
|---|---:|---:|---:|---:|
| CIFAR-10 | 200 | 96.95% | **97.08%** | 95.54% |
| CIFAR-100 | 250 | 84.29% | **84.72%** | 78.29% |

A standard ResNet-50 does not reach 99% on either dataset. Both targets
(97.0 / 83.0 with TTA) were met by the first run, so training was not extended.
Measured on Modal A100-40GB, 2026-11-26.

## Files

```
train_resnet50_cifar.py   trainer (recipe below); also exports KD logits
modal_train.py            Modal app: CPU data prep + A100 training + fp16 export
launch_remote.py          spawns a run on the deployed app (survives client death)
verify_artifacts.py       re-loads shipped checkpoints/logits and re-evaluates
teacher_eval.py           evaluates the pretrained ResNet-18 (E0 reference teacher)
artifacts/cifar10/        best.pt, best_fp16.pt, logits, metrics, history, timing
artifacts/cifar100/       same
artifacts/SUMMARY.md      results, timings, sizes, MD5s
```

`artifacts/*/*.pt` are gitignored (~280 MB); the JSON files are small and safe
to commit.

## Recipe

CIFAR stem (3x3 stride-1 conv, no max-pool) on a standard ResNet-50; SGD +
Nesterov (lr 0.1, momentum 0.9, wd 5e-4); 5-epoch warmup then cosine; batch 128;
RandAugment (n=2, m=9); random crop 32 with padding 4 + horizontal flip; random
erasing p=0.25; CutMix alpha 1.0; label smoothing 0.1; EMA 0.999; AMP; gradient
clipping 5.0; horizontal-flip TTA at the end. Seed 1, `--save-every 20`.

Cost per model: 23.5 M params, 2.596 GFLOPs forward at 1x3x32x32, 90 MB fp32 /
45 MB fp16, 1.08-1.32 A100-hours, 18-20 s per epoch.

## Reproducing on Modal

The account's payment method is on workspace `amitanshusahu`
(`amitanshu-sahu-cst-2023` rejects A100 with "Please add a payment method"), so
every command needs `--profile amitanshusahu`.

```bash
cd src/experiments/teacher
M=/home/amitanshu/Desktop/collage-stuff/.venv/bin/modal

# 1. data: download + MD5-verify + extract both CIFAR tars into the volume
$M run --profile amitanshusahu modal_train.py::prepare_data_entrypoint --datasets cifar10,cifar100

# 2. deploy once (holds the A100 function)
MODAL_GPU=A100 $M deploy --profile amitanshusahu modal_train.py

# 3. spawn runs -- do NOT use `modal run --detach`: an ephemeral detached app is
#    cancelled when the submitting client dies
$M run --profile amitanshusahu launch_remote.py::main \
    --dataset cifar10 --epochs 200 --batch-size 128 --save-every 20 --run-name cifar10_a100
$M run --profile amitanshusahu launch_remote.py::main \
    --dataset cifar100 --epochs 250 --batch-size 128 --save-every 20 --run-name cifar100_a100

# 4. monitor / detect completion
$M app logs cifar-resnet50-teacher --profile amitanshusahu
$M volume ls cifar-resnet50-teacher cifar10/cifar10_a100 --profile amitanshusahu

# 5. fetch artifacts (never pull last.pt)
$M volume get cifar-resnet50-teacher cifar10/cifar10_a100/best.pt \
    artifacts/cifar10/best.pt --profile amitanshusahu

# 6. stop everything paid
$M app stop <app-id> -y --profile amitanshusahu
```

Volumes `cifar-data-cache:/data/cifar` and
`cifar-resnet50-teacher:/<dataset>/<run_name>` live in workspace
`amitanshusahu`, mounted in the training function as `/data` and `/checkpoints`.

Local single-GPU use of the trainer is unchanged:

```bash
python train_resnet50_cifar.py --dataset cifar10 --data-dir ./data \
    --output-dir ./artifacts/cifar10 --epochs 200 --batch-size 128 --export-logits
```

## Using the logits for KD

```python
cache = torch.load("artifacts/cifar10/teacher_train_logits.pt", weights_only=True)
logits, labels = cache["logits"], cache["labels"]   # (50000, 10), fp16
soft = torch.softmax(logits[idx].float() / T, dim=1)
```

Shapes: CIFAR-10 `(50000,10)` / `(10000,10)`; CIFAR-100 `(50000,100)` /
`(10000,100)`. Each file is a dict with `logits`, `labels`, `classes`,
`dataset`, `split`, `normalization`.

The train-split logits are in-sample (99.87% / 99.46% on the 50k train set).
That is normal for KD soft targets and must never be reported as a
generalization number — use the official 10k test split for that.

## Pretrained ResNet-18 (E0 reference teacher)

`teacher_eval.py` loads `huggingface.co/edadaltocg/resnet18_cifar10` with `timm`
and reproduces 94.98% on the CIFAR-10 test set; it also caches that teacher's
logits. Two facts that matter:

- **Do not install `detectors`.** The model card's snippet uses it, but 0.1.11 is
  incompatible with `timm` 1.x and crashes at import. `teacher_eval.py`
  reproduces the CIFAR stem adaptation directly.
- **Use the checkpoint's normalization**, not the common CIFAR-10 values:
  `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2023, 0.1994, 0.201)`. The usual
  `std=(0.2470, 0.2435, 0.2616)` lowers the accuracy.

Its output JSONs were removed in the cleanup; regenerate with
`python teacher_eval.py --data-dir ./data --output-dir ./artifacts/pretrained_resnet18 --cache-train-logits`
(~4 min on 12 CPU cores) if the E0 row is needed.

## Notes and pitfalls

- **`modal run --detach` is not fire-and-forget.** Ephemeral detached apps were
  cancelled when the submitting client died ("Received a cancellation signal
  while processing input"), killing runs at epoch 19 and 7. Deploy + spawn is
  the pattern that survives.
- **Data mirrors:** tars come from the TensorFlow GCS mirror
  (`storage.googleapis.com/tensorflow/tf-keras-datasets`), MD5-checked against
  the official hashes. Never use the Toronto URLs; they are extremely slow.
  `--data-source hf` (`uoft-cs/cifar10`, `uoft-cs/cifar100`) is the fallback.
- **`verify_artifacts.py` needs a GPU.** On 4 CPU cores a single ResNet-50 pass
  over 10k images takes minutes and looks hung.
- Output paths come only from `--output-dir` / `--checkpoint-dir`; resume only
  happens with `--resume`.
