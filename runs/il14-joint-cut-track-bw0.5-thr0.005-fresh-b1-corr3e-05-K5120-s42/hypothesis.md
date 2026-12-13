# Hypothesis: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K5120-s42

The method with its cut-off tracked on Qwen3-14B (40 layers of 17,408 neurons), 128 a layer (0.74% of a layer), seed
42, 20,000 contexts. Parent in form: `il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42`. Compared
with `il14-cutoff-track-rcorr-fresh-b1-lr3e-05-K5120-s42` on the same seed. Plan: `plans/archive/2026-12-08-large-models.md`.

**Hypothesis.** What held the count on Qwen3-8B holds it here, and the thresholds' training again adds to the
untrained cut-off.

**Predictions.**
1. Fit: peak memory under 78 GB on an 80 GB card (arithmetic says about 72).
2. Count: highest 50-step mean in the first 1,000 steps under 1.35 K; multiplier peak under 5; mean threshold at the
   end between 0.9 and 1.2; count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02.
3. Stability at 3e-5: spikes in at least 13 of 139 windows (as every Qwen3-8B arm), no divergence (window mean under
   2 nats after step 1,500).
4. Test KL at exactly K below the tracked cut-off's on this seed. Size not predicted with confidence: on Qwen3-8B it
   was 2.5% at this count, appearing only in the last 1,500 updates; here 0% to 5%.

**If refuted.** 2 failing: the tracking does not carry to four batches of one context (it then takes four tracking
steps an update on 255 tokens each); look at the count by micro-batch. 4 failing (level or above the cut-off): the
method is not the best at 128 a layer on this model at this budget; reported as that.
