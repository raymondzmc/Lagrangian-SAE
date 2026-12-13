# Hypothesis: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42

Parent: `il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42` (the method on the cluster, 128 a layer, seed 42).
One change: `mask.track_cut: 0.05`. Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**Hypothesis (H1).** On Qwen3-8B the count rises to 2.36 K with the thresholds still at 1 because the correction's
first updates enlarge the activations; the multiplier (peak 22.2) then drives the thresholds past what the budget
needs and the run ends under K. With the cut-off following the batch the units keep their meaning and the control
behaves as on the smaller models.

**Predictions.**
1. Count within 10% of K by step 200 (mean over steps 150 to 200); never above 2 K after step 20.
2. The multiplier's peak in the first 1,000 steps is under 10 (parent: 22.2).
3. The mean threshold ends between 0.8 and 1.3 (parent: about 2.4 to 2.6).
4. Count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02 (parent: about 0.89).
5. Test KL at K below the parent's 0.5642 and below top-k's 0.6150 (same seed).
6. Not predicted either way (it separates H1-with-gain from H3): whether the test KL is more than 2% below the
   tracked cut-off's 0.5505.

**If refuted.** Predictions 1 to 4 failing means H2 (the control itself); stop at step 400 by the plan's rule.
