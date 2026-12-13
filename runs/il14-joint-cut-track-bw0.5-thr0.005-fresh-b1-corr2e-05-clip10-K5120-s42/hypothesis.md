# Hypothesis: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42

The method with its cut-off tracked on Qwen3-14B (40 layers of 17,408 neurons), 128 a layer (0.74% of a layer),
seed 42, 20,000 contexts, the correction at 2e-5, **every update's gradient norm clipped at 10**. Compared with
`il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42` and `il14-topk-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42` on the
same seed. Plan: `plans/archive/2026-12-08-large-models.md`.

**Why the clip.** Without it the method's run at 128 a layer left 0.7 nats for 5.6 at step 840 at 2e-5 (still there
at step 1,050) as it had at step 600 at 3e-5. Both times one update's gradient was 60 to 130 times the median (341,
then 422 and 631, against 4.9 to 5.4), and Adam turns such a gradient into a coherent step of about 3 times the rate
for ten updates. The same signature is at Qwen3-8B's one top-k excursion (712) and at its collapsed seed (1,803).
At 2e-5 the median norm of an update on this model is 4.9 and 97% are under 10. Every arm takes the clip.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100, through the updates that broke the
   unclipped runs (600 to 620 and 806 to 841 in this data order).
2. Count: highest 50-step mean in the first 1,000 steps under 1.35 K; multiplier peak under 5; mean threshold at the
   end between 0.9 and 1.2; count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02.
3. Fit: peak memory under 78 GB (the checks peaked at 69.2 and 71.1 GiB).
4. Test KL at exactly K below the tracked cut-off's and below top-k's on this seed. Against the cut-off: 0% to 5% (2.5% on Qwen3-8B at this count, appearing only in the last 1,500 updates).

**If refuted.** 1 failing: a clip at twice the median does not stop these steps (the gradient may sit in one layer,
where it is still far above that layer's own); the next thing is a clip per layer, and no further run is started
until that is thought through. 4 failing: the method is not the best at this count on this model at this budget;
reported as that.
