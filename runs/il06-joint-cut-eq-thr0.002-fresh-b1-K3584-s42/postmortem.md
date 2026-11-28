# Postmortem: il06-joint-cut-eq-thr0.002-fresh-b1-K3584-s42

Round 5: one change to the kept form (thresholds in the layer's cut-off, rate 0.005, kernel width 0.2, the correction at 1e-4, a multiplier that bounds the count from above), seed 42, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. The arm's own noise between data orders is about 0.3% (B1); the one-seed line against the baseline is 4.3%.

## 1. Health

- (o) At the end of training the mask keeps 3261 neurons a token on the test rows (-9.0% from K); the scale that brings it to exactly K is 0.943; the multiplier ends at 0.766 (the kept form: 3547, 0.993).
- (o) No non-finite value; 9 spike windows.
- (o) **Under-trained:** validation_kl changes by +2.8% over the last 20% of tokens (kept form -3.8%, baseline -3.9%).
- (o) Validation 1.8% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 340, the re-mixing matrix at 2000 [digest e].

## 3. Comparison

- (o) **0.2981 at exactly K with the count held from both sides, thresholds' rate 0.002: +2.9% against the kept form (0.2898) and -10.7% against the baseline (0.3339)**, at matched tokens.

## 4. Predictions

- P and T: worse than the kept form; the count ends 9% under K.

## 5. Where the gap comes from

- (o) By token against the kept form: 0.272 against 0.257 after frequent tokens, 0.312 against 0.295 after rare ones [logq, step 5000; the probe batch is 8 contexts, so differences of a few percent here are noise].

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.932 (kept form 0.885); thresholds moved 0.258 of their start (kept form 0.270).

## 7. Verdict

- **discard.** Test KL at exactly K 0.2948 at 40,000 contexts: +2.6% against the kept form (0.2872), -10.8% against the baseline (0.3303); final slopes +2.8% (this run) and -3.9% (baseline), under-trained. Discarded.

