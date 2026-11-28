# Postmortem: il06-joint-cut-thr0.005-corr3e-05-fresh-b1-K3584-s42

Round 5: one change to the kept form (thresholds in the layer's cut-off, rate 0.005, kernel width 0.2, the correction at 1e-4, a multiplier that bounds the count from above), seed 42, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. The arm's own noise between data orders is about 0.3% (B1); the one-seed line against the baseline is 4.3%.

## 1. Health

- (o) At the end of training the mask keeps 3603 neurons a token on the test rows (+0.5% from K); the scale that brings it to exactly K is 1.003; the multiplier ends at 0.134 (the kept form: 3547, 0.993).
- (o) No non-finite value; 1 spike windows.
- (o) **Under-trained:** validation_kl changes by -0.5% over the last 20% of tokens (kept form -3.8%, baseline -3.9%).
- (o) Validation 2.7% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1900, the re-mixing matrix at 2400 [digest e].

## 3. Comparison

- (o) **0.2858 at exactly K with the correction's rate 3e-5: -1.3% against the kept form (0.2898) and -14.4% against the baseline (0.3339)**, at matched tokens.

## 4. Predictions

- R: 1.4% below the kept form at 1e-4, above the arm's own noise; 1e-4 does not stay best for this form at 128, by a small margin. The baseline's own grid at 128 has 1e-4 ahead of 3e-5 by 1.3%.

## 5. Where the gap comes from

- (o) By token against the kept form: 0.264 against 0.257 after frequent tokens, 0.288 against 0.295 after rare ones [logq, step 5000; the probe batch is 8 contexts, so differences of a few percent here are noise].

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.877 (kept form 0.885); thresholds moved 0.200 of their start (kept form 0.270).

## 7. Verdict

- **inconclusive.** Test KL at exactly K 0.2864 at 40,000 contexts: -0.3% against the kept form (0.2872), -13.3% against the baseline (0.3303); final slopes -0.5% (this run) and -3.9% (baseline), under-trained. Carried into a combined run with the kernel's width 0.5, and checked at 64.

