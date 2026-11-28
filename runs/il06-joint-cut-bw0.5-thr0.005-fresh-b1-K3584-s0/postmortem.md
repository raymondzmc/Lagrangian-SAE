# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s0

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count -1.1% from K at the end of training on the probe batch (3546); the common scale that brings the mean count to exactly K on validation rows is 0.9959; the multiplier ends at 0.0284 [digest c, d].
- (o) No non-finite value; 12 spike windows.
- (o) **Under-trained:** validation_kl changes by -6.2% over the last 20% of tokens (top-k with the correction: -6.6%).
- (o) Validation 5.1% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1100, the re-mixing matrix at 2050 (width 0.2: 1100 and 1900) [digest e].

## 3. Comparison

- (o) **0.2910 at K on average (128 a layer, seed 0): -13.9% against this seed's top-k with the correction (0.3379), +0.6% against the same run at width 0.2 (0.2893)**, at matched tokens.

## 4. Predictions

- Below this seed's run at width 0.2 by 1% or more: **refuted** (+0.6%).
- 15% below this seed's top-k on validation: **not reached** (-13.9%).

## 5. Where the gap comes from

- (o) By token against the run at width 0.2: 0.262 against 0.261 after frequent tokens, 0.291 against 0.297 after rare ones; positions 1 to 15: 0.364 against 0.347 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 681 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.884 (width 0.2: 0.882); thresholds moved 0.272 of their start (0.258); they end between 0.754 and 1.63 (5th to 95th percentile).

## 7. Verdict

- **keep.** Test KL 0.2899 at 40,000 contexts: -13.7% against this seed's top-k with the correction (0.3359), +0.7% against width 0.2 (0.2880); final slopes -6.2% (this run) and -6.6% (top-k), both under-trained. The pass rule over three seeds, and the cut-off baseline of Amendment 2, are in the round log.

