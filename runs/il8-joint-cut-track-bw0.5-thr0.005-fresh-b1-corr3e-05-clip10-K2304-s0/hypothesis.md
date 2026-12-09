# Hypothesis: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0

The method with its cut-off tracked on Qwen3-8B, 64 a layer, **seed 0**, 20,000 contexts, in the stable recipe (every
update's gradient norm clipped at 10, the frozen model in half precision, Adam's fused step, the lean probe, the
sliced gradients; the correction at 3e-5). Plan: `plans/2026-12-08-large-models.md`.

**Why this cell.** It is the one run of the method that collapsed
(`il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s0`, the cluster, 5 Dec: the count reached 6.41 times K, the
multiplier 192, the thresholds 3.64 times the cut-off; the mask ended at 0.46 of its budget and scored 1.1149 against
top-k's 0.7197). Its log has both failures named since: the count's overshoot from the first updates, and at steps
395 to 407 gradients of norm 658 and 1,803 (median about 6), after which the training KL was above 3 nats for 1,900
steps. The report of 8 Dec says that whether tracking prevents this collapse is not known, because seed 0 was not
run again. The same seed gives the same batches in the same order, so this run meets the same updates with the
cut-off tracked and the clip on. It is the last run the credit allows; it was chosen over a third arm at 128 a layer
on seed 42 because it is the result least predictable from what is already measured.

It replaces the tracked cut-off's run at 128 a layer on seed 42 as this machine's second job: that run was lost when
its host restarted the container 58 s after its last training step (its training log is kept), and a second run of
it would say less than this one.

The baselines on this seed are the cluster's of 5 Dec, in the first recipe (not clipped, single precision): top-k
0.7197, tracked cut-off 0.6878, test KL at exactly K. The cut-off's run stayed under 1.6 nats (highest 50-step mean
after step 100); top-k's went to 2.2 (corrected at 07:25, before any number from this run was read: this line first
said neither had passed 1.7). The
method tracked on seed 42 at this count, first recipe: 0.633 as trained at 1.001 K.

**Predictions.**
1. Stability: no window of 50 steps with a mean training KL above 2 nats after step 100, steps 390 to 410 included.
2. Count: highest 50-step mean count in the first 1,000 steps under 1.35 K (6.41 in the collapsed run); multiplier
   peak under 5 (192); mean threshold at the end 0.9 to 1.2 (3.64); count over the last 500 steps within 2% of K
   (0.46); scoring scale 0.98 to 1.02 (0.707).
3. Test KL at exactly K between 0.62 and 0.66, below both baselines of this seed (0.6878 and 0.7197).
4. Peak memory under 50 GB.

**If refuted.** 1 or 2 failing: tracking and the clip do not prevent this seed's collapse. Reported as that before
the cluster day, and the cluster's Qwen3-8B runs wait for a diagnosis. 3 failing with 1 and 2 holding: the method
holds its budget on this seed and is not the best arm on it; reported as that.

**What this run cannot show.** The baselines are from the other recipe. On seed 42 at 128 a layer the tracked
cut-off's training KL over the last 1,000 steps was 2.3% lower in the first recipe than in the stable one (one run
each), so the comparison here is, if anything, against the stronger form of the baseline; the like-for-like
comparison on this seed is the cluster's.
