# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s42

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count -0.2% from K at the end of training on the probe batch (894); the common scale that brings the mean count to exactly K on validation rows is 1.0027; the multiplier ends at 0.114 [digest c, d].
- (o) No non-finite value; 4 spike windows.
- (o) **Under-trained:** validation_kl changes by -3.1% over the last 20% of tokens (top-k with the correction: -3.8%).
- (o) Validation 1.3% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1250, the re-mixing matrix at 2400 (width 0.2: 1200 and 2450) [digest e].

## 3. Comparison

- (o) **0.4585 at K on average (32 a layer, seed 42): -16.4% against this seed's top-k with the correction (0.5481), -0.7% against the same run at width 0.2 (0.4619)**, at matched tokens.

## 4. Predictions

- Not worse than the run at width 0.2 at this count (0.4619) by more than 1%: **confirmed** (-0.7%).

## 5. Where the gap comes from

- (o) By token against the run at width 0.2: 0.412 against 0.421 after frequent tokens, 0.478 against 0.481 after rare ones; positions 1 to 15: 0.553 against 0.582 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 234 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.825 (width 0.2: 0.825); thresholds moved 0.359 of their start (0.335); they end between 0.704 and 1.77 (5th to 95th percentile).

## 7. Verdict

- **keep.** Test KL 0.4544 at 40,000 contexts: -16.0% against this seed's top-k with the correction (0.5413), -0.9% against width 0.2 (0.4586); final slopes -3.1% (this run) and -3.8% (top-k), both under-trained. The pass rule over three seeds, and the cut-off baseline of Amendment 2, are in the round log.

