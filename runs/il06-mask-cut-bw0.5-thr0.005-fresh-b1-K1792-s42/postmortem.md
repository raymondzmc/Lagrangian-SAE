# Postmortem: il06-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42

Amendment 2, E: the reference without a trained correction, Qwen3-0.6B, 64 a layer, seed 42, 40,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -0.3% from K on the probe batch; scale at scoring 1.002.
- (o) No non-finite value; 0 spike windows.
- (o) **Under-trained:** validation_kl changes by -0.5% over the last 20% of tokens.
- (o) Validation 1.1% below training.

## 2. Timeline

- (o) See digest e: only the thresholds train.

## 3. Comparison

- (o) **0.9571 for the frozen form without the correction: -3.6% against the earlier mask alone (0.9923), -63.6% against top-k alone (2.6285).** With the correction the frozen form is at 0.3605 and top-k at 0.4304.

## 4. Predictions

- Far below top-k alone: **confirmed** (-63.6%).
- The two masks within 10% of each other: **confirmed** (the frozen form's selection is -3.6% against the earlier one).

## 5. Where the gap comes from

- (o) Share of kept neurons inside own-count top-k 0.678; the count varies by 410 neurons from token to token.

## 6. Surprises

- (i) The correction is worth far more than the choice of mask: adding it takes the frozen form from 0.9571 to 0.3605, and top-k from 2.6285 to 0.4304. Without it the mask's lead over top-k is -63.6%; with it, -16.2%.

## 7. Verdict

- **reference.** Test KL 0.9546 (-3.4% against the earlier mask alone, 0.9881; -63.7% against top-k alone, 2.6327); still improving at the end.

