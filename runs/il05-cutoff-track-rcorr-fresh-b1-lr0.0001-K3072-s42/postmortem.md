# Postmortem: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K3072-s42

Qwen2.5-0.5B, the Qwen model MIB scores: the tracked cut-off baseline, 128 a layer, seed 42, 40,000 fresh contexts, the correction at 1e-4 (not tuned on this model). Trained so that its mask can be read as a ranking of MLP neurons on MIB's tasks; the KL comparison is a by-product. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed.

## 1. Health

- (o) Scale at scoring 1.001; no non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -7.9% over the last 20% of tokens.
- (o) Validation 3.7% below training over the last 10% of steps.

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **0.4959 at K on average**: -4.2% against this seed's top-k with the correction (0.5177).

## 4. Predictions

- The order of the three arms is the one seen on both Qwen3 models: **confirmed** on this seed and count.
- The count ends within 1% of K: **confirmed** (scale 1.001).
- Under-trained: **confirmed**.

## 5. Where the gap comes from

- (o) Not broken down: the model is here for the circuit evaluation.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **reference.** Test KL 0.4922 (-4.6% against this seed's top-k, 0.5160). No rate was tuned on this model for any arm, so this is not a pass-rule comparison.
