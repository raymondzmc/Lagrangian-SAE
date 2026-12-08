# Hypothesis: il14-cutoff-track-rcorr-fresh-b1-lr3e-05-K2560-s42

The tracked cut-off baseline on Qwen3-14B, 64 a layer, seed 42, 20,000 contexts: a comparator of the method's run at this count.
Plan: `plans/2026-12-08-large-models.md`.

**Predictions.**
1. Fit: peak memory under 78 GB on an 80 GB card (the method's check peaked at 69.2 GiB).
2. Stability at 3e-5: spikes as on Qwen3-8B (13 to 26 of 139 windows), no divergence.
3. Order: the tracked cut-off below top-k on test KL at exactly K, by 4% to 9% (4.5% to 8.1% on Qwen3-8B, every seed).
   No prediction of either's KL: nothing has finished on this model.
