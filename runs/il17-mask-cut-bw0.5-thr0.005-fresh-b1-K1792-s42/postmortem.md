# Postmortem: il17-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42

Remove-one on Qwen3-1.7B, 64 a layer, seed 42, 20,000 fresh contexts: the correction removed. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed, (i) inferred. One seed: on this model the data order alone moves a run by up to 4.7%.

## 1. Health

- (o) Scale at scoring 1.003 (the count ends at K); no non-finite value; still improving at the end (digest c).

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **1.2387 at K on average against the frozen form's 0.4727: +162.1%.** The tracked cut-off baseline (the thresholds' training removed): 0.5205 (+10.1%); top-k with the correction: 0.5480.

## 4. Predictions

- Far above the frozen form with the correction: **confirmed** (+162.1%).

## 5. Where the gap comes from

- (o) Not broken down further; see the digest's per-layer table.

## 6. Surprises

- (o) Nothing unexpected: the correction carries most of the result, as on Qwen3-0.6B.

## 7. Verdict

- **reference.** Test KL 1.2174 against the frozen form's 0.4726 (+157.6%). The component pays for itself.
