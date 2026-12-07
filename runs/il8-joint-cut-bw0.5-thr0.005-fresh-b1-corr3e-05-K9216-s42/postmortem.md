# Postmortem: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K9216-s42

Qwen3-8B (36 layers of 12,288 neurons), 256 neurons a layer, seed 42; run by the co-author on the cluster
(`scripts/cluster/start_here.sh`, commit 3864c4c, NVIDIA A100-SXM4-80GB, 7.0 h). Every arm's correction at
3e-5, not tuned on this model; 20,000 contexts at 4 an update. **No hypothesis was written before the cluster runs**, so
there are no predictions to score. Written 7 Dec from the digest and metrics.jsonl; sections 1 to 6 use validation
numbers only.

## 1. Health (observed, digest c)

- reached the count: no (active_count 8202 against K 9216, -11.0%)
- NaN or spike: yes (0 non-finite values, 30 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.61% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.420 against train_kl_window_mean 0.489 over the last 10% of steps (-14.2%)

The count line is the finding: the mask ends at 0.89 of its budget with the multiplier at 0.00.

## 2. Timeline (observed, metrics.jsonl)

In the first 1,000 steps the count rises to 1.95 times K (mean over 50 steps) and the multiplier to 14.1; the
thresholds climb from 1 to 1.99 times the layer's cut-off and the count falls under K. From there the
one-sided penalty gives the thresholds no push upward; they barely move after step 2,000, and the count drifts down to
0.89 of K over the last 500 steps. On Qwen3-0.6B and Qwen3-1.7B the same form peaks at 1.2 to 1.7 times K with a
multiplier of 2 to 9, and ends at K (report, Qwen3-8B section).

## 3. Comparison (observed)

At the count it trained at (225.4 a layer, 0.88 of K): validation KL 0.4793. Scored at exactly K after
the common scale on its thresholds was solved to 0.922 (a point it did not train at): validation 0.4677,
against top-k's 0.4805 (-2.7%).

## 4. Predictions

None recorded before the run.

## 5. Where the gap comes from (inferred)

The count control, not the selection: the early overshoot leaves thresholds too high, and nothing brings the count
back to K. The mask therefore trains with about a fifth fewer neurons than the baselines it is compared with.

## 6. Surprises

The frozen form's controller, steady on the two smaller models, is not steady on Qwen3-8B at 4 contexts an update.

## 7. Verdict

Inconclusive as a test of the method on Qwen3-8B: the run did not hold its budget. Test KL at exactly K 0.4662 (top-k 0.4819,
-3.3%). Next: the same arm with the count held from both sides or the cut-off tracked, which is a change
to the frozen form and is the lead author's call.
