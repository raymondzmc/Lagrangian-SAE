# Hypothesis: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42

The method with its cut-off tracked on Qwen3-8B, 128 a layer, seed 42, 20,000 contexts, in the **stable recipe**:
every update's gradient norm clipped at 10, the frozen model in half precision, Adam's fused step, the lean probe,
the sliced gradients; the correction at 3e-5 as before. Compared with
`il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42` on the same seed. Plan: `plans/archive/2026-12-08-large-models.md`.

**Why.** Qwen3-8B's runs of 5 to 8 Dec were not clipped. Their logs show what broke Qwen3-14B: single updates with
gradients 20 to 200 times the median, after which two top-k runs spent hundreds of updates at 3.9 and 5.0 nats and
one run of the method collapsed. A comparison in which some baselines went through that is not a fair one, and the
method's remaining seeds would be exposed to it. This pair is the check, before the cluster runs it on three seeds,
that the method is still the best arm when every arm is clipped. 128 a layer is where its margin over the cut-off
was thinnest without the clip (2.5%).

First-recipe numbers on this seed, test KL at exactly K: top-k 0.6150 (through an excursion), tracked cut-off 0.5505,
the method tracked 0.5370.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100.
2. Count: count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02; multiplier peak under 5.
3. Fit and speed: peak memory under 50 GB; under 2 s an update on an A100 (4.9 in single precision without the
   sliced gradients).
4. Test KL at exactly K within 3% of the first recipe's 0.5370 (the clip touches about 3% of updates; half precision
   changes the reference model's logits slightly).
5. Test KL below the stable-recipe cut-off's on this seed. Size not predicted with confidence: 0% to 6%.

**If refuted.** 5 failing: under a clip the method is not the best arm at 128 a layer on Qwen3-8B on this seed;
reported as that, and the cluster's plan and the paper's claim for this model say so.
