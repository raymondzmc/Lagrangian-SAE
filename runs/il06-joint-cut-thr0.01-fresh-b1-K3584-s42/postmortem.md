# Postmortem: il06-joint-cut-thr0.01-fresh-b1-K3584-s42

Round 5: one change to the kept form (thresholds in the layer's cut-off, rate 0.005, kernel width 0.2, the correction at 1e-4, a multiplier that bounds the count from above), seed 42, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. The arm's own noise between data orders is about 0.3% (B1); the one-seed line against the baseline is 4.3%.

## 1. Health

- (o) At the end of training the mask keeps 3590 neurons a token on the test rows (+0.2% from K); the scale that brings it to exactly K is 1.001; the multiplier ends at 0.0751 (the kept form: 3547, 0.993).
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -3.4% over the last 20% of tokens (kept form -3.8%, baseline -3.9%).
- (o) Validation 1.5% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1100, the re-mixing matrix at 2100 [digest e].

## 3. Comparison

- (o) **0.2878 at exactly K with the thresholds' rate 0.01: -0.7% against the kept form (0.2898) and -13.8% against the baseline (0.3339)**, at matched tokens.

## 4. Predictions

- T: 0.7% below the kept form, about twice the arm's own noise and under the 1% at which its variants are read. At 64 a layer the same change was 2.7% worse.

## 5. Where the gap comes from

- (o) By token against the kept form: 0.257 against 0.257 after frequent tokens, 0.303 against 0.295 after rare ones [logq, step 5000; the probe batch is 8 contexts, so differences of a few percent here are noise].

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.850 (kept form 0.885); thresholds moved 0.347 of their start (kept form 0.270).

## 7. Verdict

- **inconclusive.** Test KL at exactly K 0.2850 at 40,000 contexts: -0.8% against the kept form (0.2872), -13.7% against the baseline (0.3303); final slopes -3.4% (this run) and -3.9% (baseline), under-trained. Not adopted: the rate stays 0.005 at every count.

