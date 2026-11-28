# Postmortem: il06-joint-cut-eq-thr0.002-fresh-b1-K1792-s42

Round 5: one change to the kept form (thresholds in the layer's cut-off, rate 0.005, kernel width 0.2, the correction at 1e-4, a multiplier that bounds the count from above), seed 42, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. The arm's own noise between data orders is about 0.3% (B1); the one-seed line against the baseline is 4.3%.

## 1. Health

- (o) At the end of training the mask keeps 2055 neurons a token on the test rows (+14.7% from K); the scale that brings it to exactly K is 1.082; the multiplier ends at 3.54 (the kept form: 1787, 0.998).
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -13.3% over the last 20% of tokens (kept form -5.3%, baseline -3.7%).
- (o) Validation 2.1% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 220, the re-mixing matrix at 2250 [digest e].

## 3. Comparison

- (o) **0.3776 at exactly K with the count held from both sides, thresholds' rate 0.002 (64 a layer): +5.4% against the kept form (0.3581) and -12.3% against the baseline (0.4304)**, at matched tokens.

## 4. Predictions

- The count ends within 0.5% of K: **refuted**: it ends 15% over K, and the scale that brings it to K is 1.08. Worse than the kept form by 5.4%.

## 5. Where the gap comes from

- (o) By token against the kept form: 0.321 against 0.323 after frequent tokens, 0.375 against 0.366 after rare ones [logq, step 5000; the probe batch is 8 contexts, so differences of a few percent here are noise].

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.911 (kept form 0.863); thresholds moved 0.176 of their start (kept form 0.302).

## 7. Verdict

- **discard.** Test KL at exactly K 0.3756 at 40,000 contexts: +5.2% against the kept form (0.3570), -12.3% against the baseline (0.4282); final slopes -13.3% (this run) and -3.7% (baseline), under-trained. Discarded.

