# Hypothesis: il17-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42

Parent: `il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42` (the method). One change: `mask.track_cut: 0.05`.
Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**Hypothesis (H1).** As on Qwen3-0.6B, with a larger drift to absorb (the parent's count reaches 1.78 K at step 50
with the thresholds still at 1.00, and its thresholds end at 1.37).

**Predictions.**
1. Count over K peaks under 1.4 in the first 1,000 steps (parent: 1.73 over a 50-step window).
2. The multiplier peaks under 5 (parent: 8.6).
3. The mean threshold ends between 0.9 and 1.2 (parent: 1.37).
4. Validation KL at K is not more than 4.7% above the parent's 0.4727.
5. The count over the last 500 steps is within 2% of K and the scoring scale within 0.98 to 1.02.
