# Postmortem: il17-joint-fresh-b1-lr3e-05-K1792-s42

Remove-one on Qwen3-1.7B, 64 a layer, seed 42, 20,000 fresh contexts: the cut-off units removed (the old joint arm: thresholds in each neuron's own scale at rate 0.1, kernel width 0.2; the correction at 3e-5). Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed, (i) inferred. One seed: on this model the data order alone moves a run by up to 4.7%.

## 1. Health

- (o) Scale at scoring 0.996 (the count ends at K); no non-finite value; still improving at the end (digest c).

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **0.5360 at K on average against the frozen form's 0.4727: +13.4%.** The tracked cut-off baseline (the thresholds' training removed): 0.5205 (+10.1%); top-k with the correction: 0.5480.

## 4. Predictions

- Above the frozen form by 3% to 8%: **refuted** (+13.4%).

## 5. Where the gap comes from

- (o) Not broken down further; see the digest's per-layer table.

## 6. Surprises

- (o) Without the cut-off units the joint arm is worse than the cut-off baseline, which trains no selection at all (0.5360 against 0.5205): on this model thresholds in each neuron's own scale cost more than they learn in 20,000 contexts.

## 7. Verdict

- **reference.** Test KL 0.5359 against the frozen form's 0.4726 (+13.4%). The component pays for itself.
