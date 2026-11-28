# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s1

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count -0.1% from K at the end of training on the probe batch (1791); the common scale that brings the mean count to exactly K on validation rows is 1.0027; the multiplier ends at 0.106 [digest c, d].
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -3.1% over the last 20% of tokens (top-k with the correction: -4.3%).
- (o) Validation 1.5% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1500, the re-mixing matrix at 2300 (width 0.2: 1150 and 2250) [digest e].

## 3. Comparison

- (o) **0.3628 at K on average (64 a layer, seed 1): -16.7% against this seed's top-k with the correction (0.4357), -0.5% against the same run at width 0.2 (0.3644)**, at matched tokens.

## 4. Predictions

- Not worse than this seed's run at width 0.2 by more than 1%: **confirmed** (-0.5%).
- Better by 1% or more, as at 128: **refuted**.

## 5. Where the gap comes from

- (o) By token against the run at width 0.2: 0.330 against 0.333 after frequent tokens, 0.387 against 0.384 after rare ones; positions 1 to 15: 0.418 against 0.421 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 396 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.861 (width 0.2: 0.861); thresholds moved 0.296 of their start (0.272); they end between 0.718 and 1.66 (5th to 95th percentile).

## 7. Verdict

- **keep.** Test KL 0.3587 at 40,000 contexts: -17.0% against this seed's top-k with the correction (0.4323), -0.8% against width 0.2 (0.3616); final slopes -3.1% (this run) and -4.3% (top-k), both under-trained. The pass rule over three seeds, and the cut-off baseline of Amendment 2, are in the round log.

