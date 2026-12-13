# Hypothesis: il14-cutoff-track-rcorr-fresh-b1-lr3e-05-K5120-s42

The tracked cut-off baseline on Qwen3-14B, 128 a layer, seed 42, 20,000 contexts: the comparator of
`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K5120-s42`. Plan: `plans/archive/2026-12-08-large-models.md`.

**Predictions.**
1. Fit: peak memory under 78 GB on an 80 GB card.
2. Count within 2% of K over the last 500 steps (the tracking holds it, as on every model).
3. Stability at 3e-5: spikes as on Qwen3-8B, no divergence.
4. No prediction of its KL: nothing has run on this model.
