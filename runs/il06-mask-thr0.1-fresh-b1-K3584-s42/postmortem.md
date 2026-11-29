# Postmortem: il06-mask-thr0.1-fresh-b1-K3584-s42

Amendment 2, E: the reference without a trained correction, Qwen3-0.6B, 128 a layer, seed 42, 40,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -0.7% from K on the probe batch; scale at scoring 1.001.
- (o) No non-finite value; 0 spike windows.
- (o) **Under-trained:** validation_kl changes by -0.3% over the last 20% of tokens.
- (o) Validation 2.1% below training.

## 2. Timeline

- (o) See digest e: only the thresholds train.

## 3. Comparison

- (o) **0.6810 for the earlier mask alone (thresholds in each neuron's own scale, rate 0.1): +5.6% against the frozen form without the correction (0.6451), -54.6% against top-k alone (1.5007).** With the correction the frozen form is at 0.2837 and top-k at 0.3339.

## 4. Predictions

- Far below top-k alone: **confirmed** (-54.6%).
- The two masks within 10% of each other: **confirmed** (the frozen form's selection is -5.3% against the earlier one).

## 5. Where the gap comes from

- (o) Share of kept neurons inside own-count top-k 0.646; the count varies by 662 neurons from token to token.

## 6. Surprises

- (i) The correction is worth far more than the choice of mask: adding it takes the frozen form from 0.6451 to 0.2837, and top-k from 1.5007 to 0.3339. Without it the mask's lead over top-k is -57.0%; with it, -15.0%.

## 7. Verdict

- **reference.** Test KL 0.6769 (+5.7% against the frozen form without the correction, 0.6404; -54.6% against top-k alone, 1.4917); still improving at the end.

