# Hypothesis: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42

The tracked cut-off baseline on Qwen3-14B, 128 a layer, seed 42, 20,000 contexts, the correction at 2e-5, every update's gradient norm
clipped at 10 (every arm on this model takes both; see the method's hypothesis and the plan for why). A comparator of
`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42`. Plan: `plans/archive/2026-12-08-large-models.md`.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100.
2. Fit: peak memory under 78 GB on an 80 GB card.
3. Order: the tracked cut-off below top-k on test KL at exactly K, by 4% to 9% (4.5% to 8.1% on Qwen3-8B, every seed).
   No prediction of either's KL: nothing has finished on this model.
