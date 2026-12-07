# Postmortem: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s0

Qwen3-8B (36 layers of 12,288 neurons), 64 neurons a layer, seed 0; run by the co-author on the cluster
(`scripts/cluster/start_here.sh`, commit 3864c4c, NVIDIA H200 NVL, 3.0 h). Every arm's correction at
3e-5, not tuned on this model; 20,000 contexts at 4 an update. **No hypothesis was written before the cluster runs**, so
there are no predictions to score. Written 7 Dec from the digest and metrics.jsonl; sections 1 to 6 use validation
numbers only.

## 1. Health (observed, digest c)

- reached the count: no (active_count 1022 against K 2304, -55.7%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.68% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.08 against train_kl_window_mean 1.14 over the last 10% of steps (-5.6%)

The count line is the finding: the mask ends at 0.46 of its budget with the multiplier at 114.13.

## 2. Timeline (observed, metrics.jsonl)

In the first 1,000 steps the count rises to 6.41 times K (mean over 50 steps) and the multiplier to 191.8; the
thresholds climb from 1 to 3.64 times the layer's cut-off and the count falls under K. From there the
one-sided penalty gives the thresholds no push upward; they barely move after step 2,000, and the count drifts down to
0.46 of K over the last 500 steps. On Qwen3-0.6B and Qwen3-1.7B the same form peaks at 1.2 to 1.7 times K with a
multiplier of 2 to 9, and ends at K (report, Qwen3-8B section).

## 3. Comparison (observed)

At the count it trained at (29.2 a layer, 0.46 of K): validation KL 1.1231. Scored at exactly K after
the common scale on its thresholds was solved to 0.707 (a point it did not train at): validation 1.1267,
against top-k's 0.7309 (+54.1%).

## 4. Predictions

None recorded before the run.

## 5. Where the gap comes from (inferred)

The count control, not the selection: the early overshoot leaves thresholds too high, and nothing brings the count
back to K. On this seed the overshoot ran away (the count reached 6.4 times K and the multiplier 192); the mask collapsed to under half its budget and stayed there.

## 6. Surprises

The frozen form's controller, steady on the two smaller models, is not steady on Qwen3-8B at 4 contexts an update.

## 7. Verdict

Inconclusive as a test of the method on Qwen3-8B: the run did not hold its budget. Test KL at exactly K 1.1149 (top-k 0.7197,
+54.9%). Next: the same arm with the count held from both sides or the cut-off tracked, which is a change
to the frozen form and is the lead author's call.
