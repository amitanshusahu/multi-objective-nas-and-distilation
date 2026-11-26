# Trail 3 — 0.18 M SE-Inverted Residual, 600-Epoch Attempt

**Status:** stopped early at epoch 140/600. The run was not on track for 93%, so
the remaining credit was preserved. This is a **negative result for the
cached-logit + weak-augmentation path**, not a failure of the architecture family
in general.

---

## 1. What was tested

| Item | Value |
|---|---|
| Student | SE-inverted residual, `channels=(24,36,72,112)`, depths `(1,2,1,1)`, kernels `(3,3,5,5)`, expand 4, SE on |
| Params | **180,946** |
| MACs | **18,863,968** |
| FLOPs | **37,727,936** |
| Model size | 776,966 bytes |
| Dataset | CIFAR-10, 45k train / 5k val / 10k test held out |
| KD | fixed α=0.8 CE / 0.2 KD, T=10, **no T²** |
| Teacher logits | cached train logits (clean images) |
| Augmentation | random crop + horizontal flip only |
| Epochs planned | 600 |
| Epochs completed | 140 |
| Seed | 1 |
| Optimizer | SGD 0.1, momentum 0.9, Nesterov, wd 5e-4 |
| Schedule | 5-epoch warmup + cosine (T_max=600) |
| EMA | 0.999 |

The intended winning recipe uses RandAugment/CutMix/random erasing and teacher
logits on the **same augmented batch**. That path was too slow for the remaining
credit; this run used the budget-feasible cached-logit/weak-aug variant.

---

## 2. Results

Best validation at epoch 140:

| Metric | Value |
|---|---:|
| Best raw val | **81.60%** |
| Best EMA val | **80.34%** (epoch 134) |
| Last raw val | 78.50% |
| Last EMA val | 71.24% |
| Train CE | ~0.925 |
| KD KL | ~0.0054 |
| Total loss | ~0.741 |

Per-epoch history is in `partial/history.json`.

The model learned (CE dropped from 2.30 to 0.93), but validation plateaued around
80–82%. It did **not** reach 93%, and it was far from the base paper’s 94.55%.

---

## 3. What worked

- The SE-inverted-residual model builds and profiles at exactly the target
  capacity: **0.181 M params / 18.9 M MACs**.
- The teacher checkpoint loads and the fixed KD loss runs.
- The model trains stably; no NaNs, no divergence.
- Cached-logit KD is fast and cheap.
- A real bug was found and fixed: zero-initializing the last BN of **non-residual**
  stage blocks zeroed the whole stage output and produced a 10% dead model. The
  fix (zero-init only true residual blocks) restored learning.

## 4. What did not work

- Validation plateaued at **80–82%**, not 93%.
- Cached clean-image logits with crop/flip are not enough to regularize this
  block at 0.18 M; the train CE is low (~0.93) while val is ~80%.
- The shallow 5-block layout (depths 1/2/1/1) may be too shallow to match the
  teammate’s 0.114 M model, which used a different depth/width configuration and
  Cutout/dynamic KD.
- Fixed α=0.8/T=10 KD is weak; KL is ~0.005, so the loss is almost pure CE.
- No Cutout, RandAugment, CutMix, or random erasing; the weak augmentation path
  overfits/plateaus.
- No test evaluation was run because the run was stopped early.

---

## 5. Why it was stopped

At epoch 140, the best EMA was 80.34%; the cosine schedule still had 460 epochs
left. Even a generous late-schedule recovery would not add 13 points. Continuing
would spend the remaining credit without a credible path to 93%.

The run used roughly **140 epochs × ~7 s ≈ 16–17 min** of A100, about **$0.7**,
plus two smoke tests (~$0.2). It stayed within the ~$2.9 credit.

---

## 6. What this means

This is **not** evidence that the SE-inverted-residual architecture is bad. It is
evidence that:

1. **Capacity alone is not enough.** 0.181 M is the right parameter count, but the
   shallow layout + weak augmentation is not the teammate’s 92.59% recipe.
2. **The strong-augmentation/KD-target protocol is essential.** The teammate’s
   0.114 M model reached 90.83 CE / 92.59 KD with Cutout and teacher logits on the
   augmented batch. Our cached clean-logit + crop/flip run stalled at 80%.
3. **The next run must use the real recipe**, not the budget shortcut.

---

## 7. What to run next (when new budget arrives)

Priority order:

1. **Same 0.18 M block, 600 epochs, teacher on the same augmented batch**
   (RandAugment 2/9, CutMix α=1.0, RandomErasing 0.25, EMA). This is the actual
   winning-recipe test. Expected ~35–50 min on A100, ~$1.5–2.0.
2. **Add Cutout** if the strong-aug run is still short; the teammate used Cutout
   length 8.
3. **Increase depth** to `(1,2,2,1)` or `(2,2,2,1)` and re-profile to 0.18 M;
   the current 5-block model may be too shallow.
4. **Test dynamic KD** (T 3.0→1.8, KD weight 0.70→0.30, T²) against fixed KD.
5. **Only after a ≥92% run**, run a second seed and the Pareto search.

Do not run another cached-logit/weak-aug 600-epoch job on this block; it has
already shown the plateau.

---

## 8. Artifacts

- `partial/history.json` — 140 epochs of loss/val history.
- `logs/trail3_se_cached600_v2.log` — full stdout.
- On the Modal volume: `cifar10/trail3_se_cached600_v2/best_ema.pt` (partial
  best checkpoint), `history.json`.

No final test metrics exist because the run was stopped before the test stage.

---

## 9. Claim boundary

Supported:

- The 0.18 M SE-inverted-residual block is implementable and trains stably.
- Cached-logit + weak augmentation is not enough to reach 93% at this capacity.
- The zero-init residual bug is fixed.

Not supported:

- The block reaches 93% with this recipe.
- The base paper is beaten.
- Any multi-objective or phone-latency claim for Trail 3.
