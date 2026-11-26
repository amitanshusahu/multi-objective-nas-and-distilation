# Progress Report — Teacher Models vs. the Base Paper

**Project:** Adaptive Teacher-Guided Multi-Objective NAS for Lightweight Edge Intelligence
**Base paper:** H. Shen, W. Li, Y. Li, K. Yue, R. Li, Y. Li, *Research on Compression of Teacher
Guidance Network Use Global Differential Computing Neural Architecture Search*, ICAIBD 2022,
DOI 10.1109/ICAIBD55127.2022.9820338
**Status date:** 2026-11-26 · **Scope of this report:** teacher training only (step 1 of the project loop)

---

## 1. Where the project stands

| Project step (from the problem statement) | State |
|---|---|
| 1. Train a large, high-accuracy teacher on CIFAR-10/100 | **Done** — two ResNet-50 teachers, both above the base paper's teachers |
| 2. Define the lightweight student search space | Not started |
| 3. Multi-objective search (NSGA-II) | Not started |
| 4. Adaptive KD during student training | Not started |
| 5. Hardware latency / energy benchmarking | Not started |

So: one of five steps is finished, but it is the step that sets the ceiling for everything
afterwards. Every KD result downstream is bounded by how much "dark knowledge" the teacher
actually carries, and the teacher is now materially stronger than the one in the paper we
are extending.

---

## 2. What the base paper does

- **Method.** A DARTS-style differentiable NAS in which the teacher's soft targets enter the
  *search* objective, not just the final retraining: `L_total = λ₁·L_val + (1−λ₁)·L_soft + λ₂·L_0-1`,
  with a zero-one loss on the architecture weights to suppress the excess skip-connection
  problem of DARTS. Search space: one cell with 2 input nodes, 2 intermediate nodes, 1 output
  node; operations restricted to dilated conv, depthwise-separable conv and pooling.
- **Hyper-parameters (CIFAR):** λ₁ = 0.8, λ₂ = 0.1, T = 10; 600 epochs per student, batch 128;
  augmentation described only as "standardization, normalization, and vertical flipping".
- **Hardware:** one RTX 2080 Ti for the search; deployment measured on Jetson TX2 and
  Raspberry Pi via ONNX/MNN.
- **Teachers:** mainstream backbones used off the shelf (ResNet-50, VGG-19, DenseNet-201,
  Inception-v3, ResNet-152). Training recipe for those teachers is **not reported**.
- **Reported ResNet-50 teacher accuracy:** 95.54% (CIFAR-10), 78.29% (CIFAR-100).
- **Reported best students from the ResNet-50 teacher:** 0.18 M params / 34.88 M FLOPs /
  94.55% (CIFAR-10, −0.99 pt vs teacher) and 0.43 M params / 69.50 M FLOPs / 75.80%
  (CIFAR-100, −2.49 pt vs teacher).

Note on the paper's units: its "FLOPs" column for ResNet-50 is 1304.73 M. That figure is
multiply-accumulates, not FLOPs — measured directly, our identical CIFAR adaptation is
1.298 G MACs (2.596 G FLOPs). The two agree within 0.6%, which confirms the teachers are the
same architecture at the same input resolution.

---

## 3. What we trained

Two ResNet-50 teachers, **trained from scratch by us** on Modal A100-40GB, one per dataset.
Architecture: standard ResNet-50 with the CIFAR adaptation (7×7 stride-2 stem replaced by a
3×3 stride-1 conv, max-pool removed, head resized to 10/100 classes).

Training recipe (identical for both):
SGD + Nesterov (lr 0.1, momentum 0.9, wd 5e-4); 5-epoch warmup then cosine decay; batch 128;
RandAugment (n=2, m=9); random crop 32 with padding 4 + horizontal flip; random erasing p=0.25;
CutMix α=1.0; label smoothing 0.1; EMA 0.999; AMP; gradient clipping 5.0; horizontal-flip TTA
at final evaluation; seed 1. 200 epochs (CIFAR-10), 250 epochs (CIFAR-100).

---

## 4. Head-to-head comparison (teachers)

| | Base paper (Shen 2022) | Ours, standard | Ours, + h-flip TTA | Δ vs paper (standard) | Δ vs paper (TTA) |
|---|---:|---:|---:|---:|---:|
| **CIFAR-10** | 95.54% | **96.95%** | **97.08%** | **+1.41 pt** | **+1.54 pt** |
| **CIFAR-100** | 78.29% | **84.29%** | **84.72%** | **+6.00 pt** | **+6.43 pt** |

Expressed as error reduction (the more honest scale when accuracies are high):

| | Paper error | Our error (standard) | Error reduction | Our error (TTA) | Error reduction |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 4.46% | 3.05% | **31.6%** | 2.92% | **34.5%** |
| CIFAR-100 | 21.71% | 15.71% | **27.6%** | 15.28% | **29.6%** |

Model size and cost of a forward pass (measured, not estimated):

| | Params | Forward compute @ 1×3×32×32 | fp32 ckpt | fp16 ckpt |
|---|---:|---:|---:|---:|
| Base paper (as quoted) | 25.56 M | 1304.73 M MACs | — | — |
| Ours, CIFAR-10 | 23.52 M | 2.596 GFLOPs = 1.298 G MACs | 90.01 MiB | 45.06 MiB |
| Ours, CIFAR-100 | 23.71 M | 2.596 GFLOPs = 1.298 G MACs | 90.72 MiB | 45.41 MiB |

The parameter gap is the classifier head, not the backbone: the paper quotes the stock
ImageNet ResNet-50 (1000-class fc, 7×7 stem = 25.56 M); our 10/100-class CIFAR version is
2.04 M / 1.85 M smaller with the same convolutional trunk. **The accuracy gain therefore comes
from the training recipe, not from a larger model.**

Training cost actually incurred:

| | Epochs | Wall time | A100-hours (training loop) | Per-epoch |
|---|---:|---:|---:|---:|
| CIFAR-10 | 200 | 64.8 min | 1.08 | 19.4 mean (18.2–20.7) |
| CIFAR-100 | 250 | 79.4 min | 1.32 | 19.1 mean (18.2–20.7) |

At $2.10/A100-hour these are $2.27 and $2.78 of pure GPU time; including 8 cores and 32 GiB
of host memory and container start-up the two runs cost about $3.0 and $3.7. Neither target
required an extension: 97.0% for CIFAR-10 (97.08 with TTA) and 83.0% for CIFAR-100 (84.72 with
TTA) were both cleared on the first attempt.

---

## 5. How much of this is a fair comparison

| Question | Answer |
|---|---|
| Same architecture? | Yes — ResNet-50, same CIFAR adaptation, verified by matching MAC counts (1.298 G vs 1304.73 M). |
| Same data and splits? | Yes — official 50k/10k CIFAR-10 and CIFAR-100. |
| Same training recipe? | **No, and the paper does not disclose its teacher recipe.** Our gain is a modern recipe (RandAugment, CutMix, EMA, label smoothing, cosine schedule, longer training), not a different network. |
| Is TTA inflating the number? | It adds +0.13 pt (CIFAR-10) and +0.43 pt (CIFAR-100). Report the **standard** numbers (96.95 / 84.29) when comparing to a paper that used no TTA; the TTA column is what the KD pipeline will actually use. |
| Any other confound? | Their teacher numbers are single values with no seed/variance or recipe disclosure. Ours are a single seed (1) as well. Neither side reports error bars, so a 1.4 pt CIFAR-10 gap should be described as "clear", not "statistically established". |

What the gain is plausibly attributable to: CIFAR-100 benefits far more (+6.0 pt) than
CIFAR-10 (+1.4 pt), which is the usual signature of strong augmentation + label smoothing +
longer cosine schedules — many-class problems are where regularisation and longer training pay
off, and where a 250-epoch schedule stops the model from over-fitting 50k images.

---

## 6. Verification (why these numbers can be trusted)

- Trained on real Modal A100-40GB (`NVIDIA A100-SXM4-40GB`), not a proxy or a CPU fallback.
- A **separate** container reloaded both shipped checkpoints and both logits files from the
  Modal volume and re-evaluated on the official test set: fp32 96.95 / 97.08 (TTA) and
  84.29 / 84.72; **fp16 reproduces it within 0.02 pt** (96.94 / 97.09 and 84.30 / 84.70).
- All 20 local artifact files were MD5-compared against the volume copies and match.
- KD logits validated: `(50000,10)` / `(10000,10)` and `(50000,100)` / `(10000,100)`, fp16,
  label ranges 0–9 and 0–99, test-split accuracy from the logits equals the evaluated
  accuracy exactly (96.94 / 84.29).
- In-sample teacher accuracy on the 50k train split is 99.87% / 99.46%. That is expected for
  KD soft targets and must **never** be reported as a generalization result.

---

## 7. What this means for the next steps

1. **The KD ceiling moved up.** The paper's own students lose 0.99 pt (CIFAR-10) and 2.49 pt
   (CIFAR-100) from its teacher. With teachers at 96.95/84.29 there is more room above those
   bars, and the soft targets are sharper — the CIFAR-100 teacher alone carries +6.0 pt of
   extra headroom.
2. **The bars to beat are now explicit:** CIFAR-10 ≥ 94.55% at ~0.18 M params / 34.88 M FLOPs,
   and CIFAR-100 ≥ 75.80% at ~0.43 M params / 69.50 M FLOPs — both from the paper's ResNet-50
   teacher, which is our apples-to-apples pair. (The paper's best CIFAR-100 student overall is
   76.83% at 0.47 M / 79.68 M, distilled from its ResNet-152 teacher; using that as the bar
   means also matching its 79.68 M compute budget.) Any student we report must be compared at
   matched params *and* matched compute, not just accuracy.
3. **A caveat to state in the paper:** a stronger teacher makes the student's job easier, so
   beating the paper's students is not by itself evidence that the *search* is better. The
   honest ablation is the same search + the paper's teacher quality (or the same recipe) versus
   the same search + our teacher. That ablation is cheap to run with the logits we already have.
4. **Logits are ready to use:** `teacher_train_logits.pt` / `teacher_test_logits.pt` (1.34 MiB and
   9.92 MiB) mean student training never has to run the teacher again — a forward pass per batch
   is replaced by an index into a cached tensor.

---

## 8. Honest limitations of this report

- No student, no search, no Pareto front yet: this is one step of five.
- Single seed per dataset; no variance estimate.
- The teacher recipe is ours, the baseline's is unknown, so the comparison quantifies
  "what we will actually distil from", not "an architecture improvement".
- Latency and energy — two of the four objectives in the problem statement — are unmeasured.
  No hardware has been benchmarked; energy is `not_measured`.
- The base paper's deployment numbers (TX2 / Raspberry Pi) have not been reproduced.

---

## 9. Artifacts

```
src/experiments/teacher/
  train_resnet50_cifar.py     trainer + KD logits export
  modal_train.py              Modal app (A100 training, fp16 export, model stats)
  launch_remote.py            deploy+spawn launcher for long runs
  verify_artifacts.py         independent re-evaluation from the volume
  teacher_eval.py             pretrained ResNet-18 (E0) evaluator
  artifacts/SUMMARY.md        results, timings, sizes, MD5s
  artifacts/cifar10/          best.pt (90.0 MiB), best_fp16.pt (45.1 MiB), logits, metrics, history, timing
  artifacts/cifar100/         best.pt (90.7 MiB), best_fp16.pt (45.4 MiB), logits, metrics, history, timing
```

Reproduce:

```bash
cd src/experiments/teacher
M=/home/amitanshu/Desktop/collage-stuff/.venv/bin/modal
$M run --profile amitanshusahu modal_train.py::prepare_data_entrypoint --datasets cifar10,cifar100
MODAL_GPU=A100 $M deploy --profile amitanshusahu modal_train.py
$M run --profile amitanshusahu launch_remote.py::main \
    --dataset cifar10 --epochs 200 --batch-size 128 --save-every 20 --run-name cifar10_a100
$M run --profile amitanshusahu launch_remote.py::main \
    --dataset cifar100 --epochs 250 --batch-size 128 --save-every 20 --run-name cifar100_a100
```
