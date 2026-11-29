# Postmortem: il06-mask-thr0.1-fresh-b1-K1792-s42

Amendment 2, E: the reference without a trained correction, Qwen3-0.6B, 64 a layer, seed 42, 40,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count +0.2% from K on the probe batch; scale at scoring 1.003.
- (o) No non-finite value; 0 spike windows.
- (o) **Under-trained:** validation_kl changes by -1.7% over the last 20% of tokens.
- (o) Validation 2.7% below training.

## 2. Timeline

- (o) See digest e: only the thresholds train.

## 3. Comparison

- (o) **0.9923 for the earlier mask alone (thresholds in each neuron's own scale, rate 0.1): +3.7% against the frozen form without the correction (0.9571), -62.2% against top-k alone (2.6285).** With the correction the frozen form is at 0.3605 and top-k at 0.4304.

## 4. Predictions

- Far below top-k alone: **confirmed** (-62.2%).
- The two masks within 10% of each other: **confirmed** (the frozen form's selection is -3.6% against the earlier one).

## 5. Where the gap comes from

- (o) Share of kept neurons inside own-count top-k 0.604; the count varies by 415 neurons from token to token.

## 6. Surprises

- (i) The correction is worth far more than the choice of mask: adding it takes the frozen form from 0.9571 to 0.3605, and top-k from 2.6285 to 0.4304. Without it the mask's lead over top-k is -63.6%; with it, -16.2%.

## 7. Verdict

- **reference.** Test KL 0.9881 (+3.5% against the frozen form without the correction, 0.9546; -62.5% against top-k alone, 2.6327); still improving at the end.

