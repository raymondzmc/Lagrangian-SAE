# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s1

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count +0.1% from K at the end of training on the probe batch (3586); the common scale that brings the mean count to exactly K on validation rows is 1.0014; the multiplier ends at 0.0764 [digest c, d].
- (o) No non-finite value; 9 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.6% over the last 20% of tokens (top-k with the correction: -5.8%).
- (o) Validation 4.2% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1050, the re-mixing matrix at 2100 (width 0.2: 700 and 2050) [digest e].

## 3. Comparison

- (o) **0.2869 at K on average (128 a layer, seed 1): -13.1% against this seed's top-k with the correction (0.3302), -1.4% against the same run at width 0.2 (0.2909)**, at matched tokens.

## 4. Predictions

- Below this seed's run at width 0.2 by 1% or more: **confirmed** (-1.4%).
- 15% below this seed's top-k on validation: **not reached** (-13.1%).

## 5. Where the gap comes from

- (o) By token against the run at width 0.2: 0.257 against 0.271 after frequent tokens, 0.293 against 0.301 after rare ones; positions 1 to 15: 0.359 against 0.405 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 658 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.885 (width 0.2: 0.884); thresholds moved 0.271 of their start (0.261); they end between 0.756 and 1.62 (5th to 95th percentile).

## 7. Verdict

- **keep.** Test KL 0.2846 at 40,000 contexts: -13.4% against this seed's top-k with the correction (0.3287), -2.0% against width 0.2 (0.2906); final slopes -4.6% (this run) and -5.8% (top-k), both under-trained. The pass rule over three seeds, and the cut-off baseline of Amendment 2, are in the round log.

