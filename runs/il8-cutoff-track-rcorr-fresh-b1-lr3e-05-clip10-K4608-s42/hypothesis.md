# Hypothesis: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42

The tracked cut-off baseline on Qwen3-8B, 128 a layer, seed 42, 20,000 contexts, in the stable recipe (the clip at
10, the frozen model in half precision, the fused step, the lean probe, the sliced gradients; the correction at
3e-5): the comparator of `il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42`. Plan:
`plans/archive/2026-12-08-large-models.md`. First-recipe number on this seed: 0.5505.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100.
2. Count within 2% of K over the last 500 steps.
3. Test KL at exactly K within 3% of the first recipe's 0.5505 (this run had no excursion there; the clip should
   change little).
