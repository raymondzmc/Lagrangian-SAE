# Hypothesis: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-K5120-s42

The method with its cut-off tracked on Qwen3-14B (40 layers of 17,408 neurons), 128 a layer (0.74% of a layer),
seed 42, 20,000 contexts, **the correction at 2e-5**. Compared with
`il14-cutoff-track-rcorr-fresh-b1-lr2e-05-K5120-s42` and `il14-topk-rcorr-fresh-b1-lr2e-05-K5120-s42` on the same seed.
Plan: `plans/archive/2026-12-08-large-models.md`.

**Why 2e-5.** The first run of the method on this model, at 3e-5 and 128 a layer
(`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K5120-s42`, stopped), left 0.9 nats for 5.5 at step 600 and
stayed there for 200 updates, with the count at K and the multiplier under 1: the correction's step, not the count.
2e-5 is the rate the plan named beforehand for that case; every arm on this model takes it.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100; spikes in fewer of the 139 windows
   than Qwen3-8B's arms at 3e-5 (13 to 26).
2. Count: highest 50-step mean in the first 1,000 steps under 1.35 K; multiplier peak under 5; mean threshold at the
   end between 0.9 and 1.2; count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02.
3. Fit: peak memory under 78 GB (the check at 3e-5 peaked at 69.2 GiB).
4. Test KL at exactly K below the tracked cut-off's and below top-k's on this seed. Against the cut-off: 0% to 5% (2.5% on Qwen3-8B at this count, appearing only in the last 1,500 updates).

**If refuted.** 1 failing: 2e-5 is still too large a step on this model; the rate is lowered again for every arm
and that is said. 4 failing: the method is not the best at this count on this model at this budget; reported as that.
