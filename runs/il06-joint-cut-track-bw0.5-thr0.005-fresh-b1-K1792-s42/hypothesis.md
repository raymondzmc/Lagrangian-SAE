# Hypothesis: il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-K1792-s42

Parent: `il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42` (the method). One change: `mask.track_cut: 0.05`.
Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**Hypothesis (H1).** The early rise of the count is the activations growing under the correction, in units fixed at
calibration. A cut-off that follows the batch absorbs it, so the thresholds no longer have to.

**Predictions.**
1. Count over K peaks under 1.25 in the first 1,000 steps (parent: 1.32 over a 50-step window).
2. The multiplier peaks under 3.2 (the parent's peak).
3. The mean threshold ends between 0.9 and 1.15 (parent: 1.26).
4. Validation KL at K is not more than 1.4% above the parent's 0.3605 (no cost where the method works). Lower is
   possible but not predicted.
5. The count over the last 500 steps is within 2% of K and the scoring scale within 0.98 to 1.02.
