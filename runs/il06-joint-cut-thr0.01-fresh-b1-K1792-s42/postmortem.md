# Postmortem: il06-joint-cut-thr0.01-fresh-b1-K1792-s42

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.5% from K at the end of training (1784); the multiplier ends at 0.118 and the scale for exactly K is 0.997 [digest c, logq].
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -5.0% over the last 20% of tokens (baseline -3.7%).
- (o) Validation 2.0% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1450, the re-mixing matrix at 2250 [digest e].

## 3. Comparison

- (o) **0.3679 at exactly K (64 a layer, seed 42, thresholds' rate 0.01): -14.5% against this seed's baseline (0.4304)** at matched tokens.
- (o) Against the old joint arm at this count and seed (0.3807): -3.4%.
- (o) Against the same run at rate 0.005 (0.3581): +2.7%.

## 4. Predictions

- Within 4.3% of the rate-0.005 run: **confirmed** (+2.7%); more than 4.3% below it, so the rate would be raised again: **refuted**. 0.005 is the best of 0.002, 0.005 and 0.01 at 64 a layer.
- The count ends within 1% of K: **confirmed** (-0.5%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.326 against 0.369 after frequent tokens, 0.385 against 0.472 after rare ones. By position: 0.495 against 0.631 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 29 to 140 neurons a layer against 64; the count varies by 396 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.825; the thresholds end between 0.676 and 1.92 (5th to 95th percentile) from a start of 1.

## 7. Verdict

- **discard.** Test KL at exactly K 0.3655 at 40,000 contexts: -14.7% against this seed's baseline (0.4282), -3.0% against the old joint arm; final slopes -5.0% (this run) and -3.7% (baseline) over the last 20% of tokens, both under-trained. The rate stays 0.005.

