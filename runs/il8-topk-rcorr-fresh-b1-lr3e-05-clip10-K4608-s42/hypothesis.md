# Hypothesis: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42

Top-k with the trained correction on Qwen3-8B, 128 a layer, seed 42, 20,000 contexts, in the stable recipe (the clip
at 10, the frozen model in half precision, the fused step, the lean probe, the sliced gradients; the correction at
3e-5): the third arm beside `il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42` and
`il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42`. Plan: `plans/archive/2026-12-08-large-models.md`.

**Why this arm.** Its first-recipe run on this seed (0.6150) spent steps 500 to 1,000 at 3.9 nats after gradient
norms of 331 and 712, and ended above its other two seeds (0.5846 and 0.6062). Clipped, it is expected to be the arm
that gains most, so the method's margin over top-k is the one the clip could shrink.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100.
2. Test KL at exactly K below its first-recipe 0.6150, between 0.57 and 0.61 (its other seeds' range, a little
   lower for the clip).
3. Order: above the stable-recipe tracked cut-off's and the method's on this seed.
