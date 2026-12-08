# Hypothesis: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K2560-s42

The method with its cut-off tracked on Qwen3-14B, 64 a layer (0.37% of a layer), seed 42, 20,000 contexts. Compared
with `il14-cutoff-track-rcorr-fresh-b1-lr3e-05-K2560-s42` and `il14-topk-rcorr-fresh-b1-lr3e-05-K2560-s42` on the
same seed. Plan: `plans/2026-12-08-large-models.md`. Written after the fit check (peak 69.2 GiB, 2.17 s an update,
count 1.0 to 1.5 K over the first 30 updates) and before any full run on this model has passed step 100.

**Predictions.**
1. Count: highest 50-step mean in the first 1,000 steps under 1.35 K; multiplier peak under 5; mean threshold at the
   end between 0.9 and 1.2; count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02.
2. Stability at 3e-5: spikes in at least 13 of 139 windows, no divergence (window mean under 2 nats after step 1,500).
3. Test KL at exactly K below the tracked cut-off's and below top-k's on this seed. Against the cut-off the size on
   Qwen3-8B at this count was 7.1%, visible in the training loss from step 1,000; here 3% to 10%.
