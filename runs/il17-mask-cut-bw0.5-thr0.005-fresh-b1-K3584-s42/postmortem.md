# Postmortem: il17-mask-cut-bw0.5-thr0.005-fresh-b1-K3584-s42

Remove-one on Qwen3-1.7B, 128 a layer, seed 42, 20,000 fresh contexts: the correction removed. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed, (i) inferred. One seed: on this model the data order alone moves a run by up to 4.7%.

## 1. Health

- (o) Scale at scoring 1.003 (the count ends at K); no non-finite value; still improving at the end (digest c).

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **0.8135 at K on average against the frozen form's 0.3487: +133.3%.** The tracked cut-off baseline (the thresholds' training removed): 0.3684 (+5.6%); top-k with the correction: 0.4049.

## 4. Predictions

- Far above the frozen form with the correction: **confirmed** (+133.3%).

## 5. Where the gap comes from

- (o) Not broken down further; see the digest's per-layer table.

## 6. Surprises

- (o) Nothing unexpected: the correction carries most of the result, as on Qwen3-0.6B.

## 7. Verdict

- **reference.** Test KL 0.8119 against the frozen form's 0.3498 (+132.1%). The component pays for itself.
