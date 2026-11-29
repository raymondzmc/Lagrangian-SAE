# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b4-K3584-s42

Amendment 2, F: the frozen form at 160,000 fresh contexts, 128 a layer, seed 42, Qwen3-0.6B. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -0.5% from K at the end; no non-finite value; 27 of 439 windows hold a spike [digest c].
- (o) **Under-trained:** validation_kl still changes by -3.0% over the last 10% of steps.
- (o) Validation 2.6% below training.

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **0.2351 at K on average: -13.8% against top-k with the correction at the same tokens (0.2729), -9.8% against the tracked cut-off (0.2606).** At 40,000 contexts: -15.0% and -7.5%.

## 4. Predictions

- The lead over top-k stays near the 14.5% of 40,000 contexts: **confirmed** (-13.8%).
- Still improving at the end: **confirmed**.

## 5. Where the gap comes from

- (o) Not broken down further; the three arms' digests share their per-layer tables.

## 6. Surprises

- (o) With four times the text the cut-off baseline's lead over top-k shrinks (-8.1% at 40,000 contexts, -4.5% at 160,000) while the method's lead over the cut-off baseline grows (-7.5% to -9.8%). (i) A varying count helps most early; the trained thresholds keep paying.

## 7. Verdict

- **keep.** Test KL 0.2339 at 160,000 contexts: -13.3% against top-k with the correction (0.2698), -9.5% against the tracked cut-off (0.2585); all three still improving. The lead over top-k at 128 a layer holds with four times the text and stays under 15%.
