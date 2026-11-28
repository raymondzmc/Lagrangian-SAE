# Postmortem: il06-joint-cut-eq-thr0.005-fresh-b1-K1792-s42

Round 5: one change to the kept form (thresholds in the layer's cut-off, rate 0.005, kernel width 0.2, the correction at 1e-4, a multiplier that bounds the count from above), seed 42, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. The arm's own noise between data orders is about 0.3% (B1); the one-seed line against the baseline is 4.3%.

## 1. Health

- (o) At the end of training the mask keeps 1785 neurons a token on the test rows (-0.4% from K); the scale that brings it to exactly K is 0.997; the multiplier ends at 1.58 (the kept form: 1787, 0.998).
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -8.9% over the last 20% of tokens (kept form -5.3%, baseline -3.7%).
- (o) Validation 2.6% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 230, the re-mixing matrix at 2100 [digest e].

## 3. Comparison

- (o) **0.3732 at exactly K with the count held from both sides (64 a layer): +4.2% against the kept form (0.3581) and -13.3% against the baseline (0.4304)**, at matched tokens.

## 4. Predictions

- Not worse than the kept form by more than 1%: **refuted** (4.2% worse).

## 5. Where the gap comes from

- (o) By token against the kept form: 0.336 against 0.323 after frequent tokens, 0.373 against 0.366 after rare ones [logq, step 5000; the probe batch is 8 contexts, so differences of a few percent here are noise].

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.866 (kept form 0.863); thresholds moved 0.302 of their start (kept form 0.302).

## 7. Verdict

- **discard.** Test KL at exactly K 0.3664 at 40,000 contexts: +2.6% against the kept form (0.3570), -14.4% against the baseline (0.4282); final slopes -8.9% (this run) and -3.7% (baseline), under-trained. Discarded.

