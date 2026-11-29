# Postmortem: il06-cutoff-track-rcorr-fresh-b4-lr0.0001-K3584-s42

Amendment 2, F: the tracked cut-off baseline at 160,000 fresh contexts, 128 a layer, seed 42, Qwen3-0.6B. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -0.6% from K at the end; no non-finite value; 25 of 439 windows hold a spike [digest c].
- (o) **Under-trained:** validation_kl still changes by -2.7% over the last 10% of steps.
- (o) Validation 1.7% below training.

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **0.2606 at K on average: -4.5% against top-k with the correction (0.2729); the frozen form (0.2351) is -9.8% against this run.**

## 4. Predictions

- Between top-k and the frozen form: **confirmed**.
- The scale at scoring within 2% of 1: **confirmed** (1.001).

## 5. Where the gap comes from

- (o) Not broken down further; the three arms' digests share their per-layer tables.

## 6. Surprises

- (o) With four times the text the cut-off baseline's lead over top-k shrinks (-8.1% at 40,000 contexts, -4.5% at 160,000) while the method's lead over the cut-off baseline grows (-7.5% to -9.8%). (i) A varying count helps most early; the trained thresholds keep paying.

## 7. Verdict

- **baseline.** Test KL 0.2585: -4.2% against top-k with the correction; the frozen form is -9.5% against it. The second matched-token baseline at 128 a layer.
