# Postmortem: il06-joint-cut-thr0.005-corr0.0003-fresh-b1-K3584-s42

Round 5: one change to the kept form (thresholds in the layer's cut-off, rate 0.005, kernel width 0.2, the correction at 1e-4, a multiplier that bounds the count from above), seed 42, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. The arm's own noise between data orders is about 0.3% (B1); the one-seed line against the baseline is 4.3%.

## 1. Health

- (o) At the end of training the mask keeps 3406 neurons a token on the test rows (-5.0% from K); the scale that brings it to exactly K is 0.965; the multiplier ends at 0 (the kept form: 3547, 0.993).
- (o) No non-finite value; 6 spike windows.
- (o) **Under-trained:** validation_kl changes by -10.0% over the last 20% of tokens (kept form -3.8%, baseline -3.9%).
- (o) Validation 3.1% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 290, the re-mixing matrix at 2150 [digest e].

## 3. Comparison

- (o) **0.3688 at exactly K with the correction's rate 3e-4: +27.3% against the kept form (0.2898) and +10.4% against the baseline (0.3339)**, at matched tokens.

## 4. Predictions

- R: far worse (27% above the kept form), as 3e-4 was for the baseline and the old joint arm.

## 5. Where the gap comes from

- (o) By token against the kept form: 0.322 against 0.257 after frequent tokens, 0.374 against 0.295 after rare ones [logq, step 5000; the probe batch is 8 contexts, so differences of a few percent here are noise].

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.900 (kept form 0.885); thresholds moved 0.396 of their start (kept form 0.270).

## 7. Verdict

- **discard.** Test KL at exactly K 0.3639 at 40,000 contexts: +26.7% against the kept form (0.2872), +10.2% against the baseline (0.3303); final slopes -10.0% (this run) and -3.9% (baseline), under-trained. Discarded.

