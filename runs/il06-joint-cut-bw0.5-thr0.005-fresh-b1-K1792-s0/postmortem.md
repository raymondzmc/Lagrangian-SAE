# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s0

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count -0.9% from K at the end of training on the probe batch (1775); the common scale that brings the mean count to exactly K on validation rows is 0.9973; the multiplier ends at 0.0432 [digest c, d].
- (o) No non-finite value; 10 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.7% over the last 20% of tokens (top-k with the correction: -4.2%).
- (o) Validation 1.5% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1100, the re-mixing matrix at 2250 (width 0.2: 1200 and 2150) [digest e].

## 3. Comparison

- (o) **0.3750 at K on average (64 a layer, seed 0): -13.5% against this seed's top-k with the correction (0.4337), +2.1% against the same run at width 0.2 (0.3673)**, at matched tokens.

## 4. Predictions

- Not worse than this seed's run at width 0.2 by more than 1%: **refuted** (+2.1%).
- Better by 1% or more, as at 128: **refuted**.

## 5. Where the gap comes from

- (o) By token against the run at width 0.2: 0.345 against 0.327 after frequent tokens, 0.394 against 0.390 after rare ones; positions 1 to 15: 0.468 against 0.446 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 399 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.862 (width 0.2: 0.861); thresholds moved 0.321 of their start (0.293); they end between 0.735 and 1.71 (5th to 95th percentile).

## 7. Verdict

- **keep.** Test KL 0.3737 at 40,000 contexts: -13.6% against this seed's top-k with the correction (0.4326), +1.9% against width 0.2 (0.3667); final slopes -4.7% (this run) and -4.2% (top-k), both under-trained. The pass rule over three seeds, and the cut-off baseline of Amendment 2, are in the round log.

