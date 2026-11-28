# Postmortem: il06-joint-cut-bw1-thr0.005-fresh-b1-K3584-s42

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count -0.3% from K at the end of training on the probe batch (3572); the common scale that brings the mean count to exactly K on validation rows is 1.0014; the multiplier ends at 0.102 [digest c, d].
- (o) No non-finite value; 6 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.0% over the last 20% of tokens (top-k with the correction: -3.9%).
- (o) Validation 2.6% below training over the last 10% of steps.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 750, the re-mixing matrix at 2050 (width-0.5 run: 750 and 2050) [digest e].

## 3. Comparison

- (o) **0.2843 at K on average with the kernel's width 1.0: +0.2% against the width-0.5 run (0.2837) and -14.9% against top-k with the correction (0.3339)**, 128 a layer, seed 42, at matched tokens.

## 4. Predictions

- Below the width-0.5 run by 1% or more (noise still limits at 0.5): **refuted** (+0.2%).
- Above it (the bias of so wide a kernel costs more than the noise it removes): **confirmed**.

## 5. Where the gap comes from

- (o) By token against the width-0.5 run: 0.260 against 0.256 after frequent tokens, 0.287 against 0.288 after rare ones; positions 1 to 15: 0.353 against 0.428 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 653 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.893 (width-0.5 run: 0.884); thresholds moved 0.281 of their start (0.280); they end between 0.775 and 1.64 (5th to 95th percentile).

## 7. Verdict

- **discard.** Test KL 0.2825 at 40,000 contexts: +0.1% against the width-0.5 run (0.2823), -14.5% against top-k with the correction (0.3303); final slopes -4.0% (this run), -4.5% (width 0.5), -3.9% (top-k), all under-trained. The width stays 0.5: 0.2, 0.5 and 1.0 give 0.2898, 0.2837 and 0.2843 on validation.

