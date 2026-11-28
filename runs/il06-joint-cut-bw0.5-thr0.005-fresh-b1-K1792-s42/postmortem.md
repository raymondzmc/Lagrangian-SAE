# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count -0.3% from K at the end of training on the probe batch (1787); the common scale that brings the mean count to exactly K on validation rows is 1.0014; the multiplier ends at 0.0580 [digest c, d].
- (o) No non-finite value; 6 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.8% over the last 20% of tokens (top-k with the correction: -3.7%).
- (o) Validation 1.2% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 950, the re-mixing matrix at 2200 (width 0.2: 850 and 2200) [digest e].

## 3. Comparison

- (o) **0.3605 at K on average (64 a layer, seed 42): -16.2% against this seed's top-k with the correction (0.4304), +0.7% against the same run at width 0.2 (0.3581)**, at matched tokens.

## 4. Predictions

- Not worse than this seed's run at width 0.2 by more than 1%: **confirmed** (+0.7%).
- Better by 1% or more, as at 128: **refuted**.

## 5. Where the gap comes from

- (o) By token against the run at width 0.2: 0.327 against 0.323 after frequent tokens, 0.375 against 0.366 after rare ones; positions 1 to 15: 0.409 against 0.479 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 398 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.863 (width 0.2: 0.863); thresholds moved 0.329 of their start (0.302); they end between 0.738 and 1.72 (5th to 95th percentile).

## 7. Verdict

- **keep.** Test KL 0.3573 at 40,000 contexts: -16.6% against this seed's top-k with the correction (0.4282), +0.1% against width 0.2 (0.3570); final slopes -4.8% (this run) and -3.7% (top-k), both under-trained. The pass rule over three seeds, and the cut-off baseline of Amendment 2, are in the round log.

