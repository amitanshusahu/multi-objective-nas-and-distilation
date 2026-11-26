# Budget-Scoped Plan: No Energy, Phone as Edge Device, 50-Candidate Search

**Constraints:** ~$24 left (of $30; $6 spent on teachers), no Raspberry Pi/Jetson, one phone available, energy removed.
**Decision:** use the phone as the edge measurement device via a browser/WASM benchmark; optimize **accuracy, latency, size**; run a **50-candidate pilot search**, not a 300-candidate publication-scale search.

This is a scoped-down version of `05-next-architecture.md`, not a different project. The claims must be scoped to match the budget.

---

## 1. What changes

| Original plan | Budget-scoped plan |
|---|---|
| Four objectives: accuracy, latency, energy, size | **Three objectives:** accuracy, latency, size |
| Raspberry Pi / Jetson | **Phone browser (ONNX Runtime Web/WASM)** |
| 300+ candidate evaluations | **50 candidates per method** (NSGA-II and random), 20–30 epochs |
| 200–300 epoch retraining | **100 epochs** for top-k finalists |
| 3 seeds everywhere | 1 seed for search; **3 seeds for finalists and KD ablation** |
| Large checkpoint transfer | Checkpoints stay on Modal volume; download final fp16 models once |

**Do not claim four-objective optimization.** Say: “three measured objectives (accuracy, latency, size); energy is not measured.” The base paper also did not measure energy, so this is still an improvement on its single-objective search.

---

## 2. Revised architecture

```
[0] TEACHER ARTIFACTS  (DONE)
    ResNet-50 CIFAR-10 96+   |   ResNet-50 CIFAR-100 84+
    -> test metrics, train/test logits, class order, mean/std, hash
                         |
                         v
[1] STUDENT SEARCH SPACE  (small, audited)
    depth 1–4, channel patterns up to [64,128,256],
    kernel 3/5, regular/depthwise, optional SE
    ~80–100 legal configs; params/FLOPs audited
                         |
                         v
[2] INNER LOOP — NSGA-II, 50 candidates per method
    init -> tournament -> crossover -> mutation -> train (20–30 epochs)
         -> CE + adaptive KD
         -> val accuracy + params/FLOPs/size + proxy latency
         -> non-dominated sort + crowding + elitist replacement
         -> Pareto archive (validation only)
                         |
                         | top-3
                         v
[3] OUTER LOOP — FINALIZE + PHONE
    top-3 retrain (100 epochs, 3 seeds)
    -> ONNX export + numerical check
    -> phone browser/WASM latency (median/p95)
    -> calibrate/re-rank -> constrained/knee selection
    -> final test once -> mean ± std, macro P/R/F1
                         |
                         v
[4] EVIDENCE
    E1 CE vs fixed KD vs adaptive vs reversed (fixed arch, 2–3 seeds)
    E2 random vs NSGA-II at equal budget (50 vs 50)
    E3 accuracy-only vs Pareto/constrained selection
    E4 proxy vs phone latency (rank correlation)
    E5 base paper at matched params/FLOPs
```

**Energy block removed.** No `energy_j` claims; use `null`/`not_measured`.

---

## 3. Budget

Assumptions: A100 ≈ $2.50/hour (check Modal billing); student models 0.05–0.30 M params; 20–30 search epochs; 100 final epochs. Times are estimates, not guarantees.

| Item | Runs | Time | Cost |
|---|---:|---:|---:|
| E1 KD ablation | 4 variants × 2 seeds × 50 epochs | 30–60 min | $1–2 |
| Search: NSGA-II | 50 candidates × 20–30 epochs | 1–2 h | $2.5–5 |
| Search: random baseline | 50 candidates × 20–30 epochs | 1–2 h | $2.5–5 |
| Top-3 retrain, CIFAR-10 | 3 models × 3 seeds × 100 epochs | 30–60 min | $1.5–2.5 |
| Phone benchmark | 3 models | 15 min | $0 |
| CIFAR-100 search (smaller) | 30–40 candidates × 2 methods × 20 epochs | 1–2 h | $2.5–5 |
| CIFAR-100 finalists | 3 models × 2 seeds × 100 epochs | 20–40 min | $1–1.5 |
| **Total** | | **~4–7 h** | **~$11–21** |

That leaves **$3–13 buffer**. If the search is slower than expected, stop after CIFAR-10 and run CIFAR-100 only on finalists; or reduce CIFAR-100 search to 20 candidates per method.

**Important:** 50 candidates is a **pilot**, not a publication-grade NAS evaluation. With a ~90-config space, 50 candidates is a substantial sample, but the NSGA-II vs random comparison will have high variance with one seed. Report it as a pilot; if the result is promising, extend later. Do not overclaim statistical significance.

---

## 4. Phone benchmark protocol

### Option A — browser/WASM (recommended, works on Android and iPhone)

1. Export top-3 students to ONNX:
   ```python
   torch.onnx.export(model, dummy, "student.onnx", opset_version=17,
                     input_names=["input"], output_names=["logits"])
   ```
   Verify PyTorch vs ONNX logits on 100 test images.
2. Create a small `bench.html` using ONNX Runtime Web:
   - `ort.InferenceSession("student.onnx", { executionProviders: ["wasm"] })`
   - input shape `1×3×32×32`
   - warm-up 20 runs
   - timed 200 runs with `performance.now()`
   - report median and p95
3. Serve from the laptop:
   ```bash
   python3 -m http.server 8000
   ```
4. Phone opens `http://<laptop-LAN-IP>:8000/bench.html`.
5. Run 3 sessions; record phone model, OS, browser, WASM threads, battery saver off, screen on.

**Label it:** “phone browser, ONNX Runtime Web/WASM, batch 1, median/p95.” This is a real phone measurement, but not a native app and not a Raspberry Pi. Do not compare it directly to the base paper’s TX2/Pi FPS.

### Option B — Android Termux (more native)

```bash
pkg install python
pip install onnxruntime numpy
python phone_bench.py student.onnx
```

Use the same warm-up/repetition protocol. This measures native CPU inference, closer to an app. It is Android-only; the browser route is universal.

### What to measure

| Metric | How |
|---|---|
| Latency | Median and p95 over 200 runs after 20 warm-ups |
| Model size | ONNX file bytes |
| Accuracy check | 100 test images; compare predictions with PyTorch |
| Rank correlation | Spearman between desktop proxy latency and phone latency |

If the phone ranking differs from the desktop ranking, that is evidence that proxy latency is not enough — a useful result, not a failure.

---

## 5. Experiment matrix (scoped)

| ID | Comparison | Budget | What it proves |
|---|---|---|---|
| E1 | CE vs fixed KD vs adaptive vs reversed, fixed architecture | 4 × 2–3 seeds × 50 epochs | Whether adaptive KD helps at all |
| E2 | NSGA-II vs random, equal budget | 50 vs 50 candidates, 20–30 epochs, 1 seed | Whether evolution beats random |
| E3 | Accuracy-only vs Pareto/constrained, same candidate pool | Reuse E2 | Whether multi-objective selection matters |
| E4 | Desktop proxy vs phone latency, top-3 | 3 models, 3 sessions | Whether proxy ranking is trustworthy |
| E5 | Base paper at matched params/FLOPs | Top-3 retrain | Whether the student is competitive |
| E6 | Search cost | All runs | Whether the method is affordable |

**Minimum credible set:** E1 + E2 + E3 + E4 + E5 + E6. E2 is a pilot; report the budget and variance honestly.

---

## 6. What to claim, what not to claim

**Safe:**
- “We optimize a three-objective Pareto front over accuracy, latency, and model size.”
- “We report phone-browser latency, not Raspberry Pi latency.”
- “At a matched candidate-training budget, NSGA-II is compared with random search.”
- “Capacity-conditioned KD is evaluated against fixed KD at a fixed architecture.”
- “Energy is not measured; we do not claim energy optimization.”

**Unsafe:**
- “Four-objective optimization” — energy was removed.
- “Edge deployment on Raspberry Pi/Jetson” — the phone is the device; label the runtime.
- “99% accuracy” — not achievable for a standard ResNet-50.
- “Publication-scale NAS” — 50 candidates is a pilot.
- “NSGA-II beats random” — unless E2 supports it; otherwise report the negative result.

---

## 7. Actionable steps

1. **Freeze teachers.** Save test metrics, train/test logits, class order, mean/std, hashes.
2. **Build the student factory.** ~80–100 configs; params/FLOPs; validity gate.
3. **Run E1.** Fixed architecture; CE vs fixed KD vs adaptive vs reversed; 2–3 seeds; 50 epochs.
4. **Implement full NSGA-II.** Population, tournament, crossover, mutation, non-dominated sort, crowding, replacement.
5. **Run E2 pilot.** 50 NSGA-II + 50 random, 20–30 epochs, CIFAR-10, one seed.
6. **Select top-3; retrain 100 epochs, 3 seeds.**
7. **Export ONNX; run the phone benchmark; compute rank correlation.**
8. **Compare with the base paper at matched params/FLOPs.**
9. **CIFAR-100:** 30–40 candidates per method, then top-3 finalists.
10. **Write the paper with the scoped claims.**

If E1 shows no adaptive-KD gain, pivot the paper to the multi-objective + phone-calibration result, and report the KD ablation as a negative result. Do not force the adaptive claim.
