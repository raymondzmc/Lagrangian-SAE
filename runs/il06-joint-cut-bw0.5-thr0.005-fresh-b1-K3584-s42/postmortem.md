# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42

Round 5: one change to the kept form (thresholds in the layer's cut-off, rate 0.005, kernel width 0.2, the correction at 1e-4, a multiplier that bounds the count from above), seed 42, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. The arm's own noise between data orders is about 0.3% (B1); the one-seed line against the baseline is 4.3%.

## 1. Health

- (o) At the end of training the mask keeps 3601 neurons a token on the test rows (+0.5% from K); the scale that brings it to exactly K is 1.003; the multiplier ends at 0.0646 (the kept form: 3547, 0.993).
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.5% over the last 20% of tokens (kept form -3.8%, baseline -3.9%).
- (o) Validation 2.9% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 750, the re-mixing matrix at 2050 [digest e].

## 3. Comparison

- (o) **0.2837 at exactly K with the kernel's width 0.5: -2.1% against the kept form (0.2898) and -15.0% against the baseline (0.3339)**, at matched tokens.

## 4. Predictions

- T (the thresholds' gradient is noise-limited): **supported**. Wider is better (0.2837 at 0.5, 0.2898 at 0.2, 0.2907 at 0.1).

## 5. Where the gap comes from

- (o) By token against the kept form: 0.256 against 0.257 after frequent tokens, 0.288 against 0.295 after rare ones [logq, step 5000; the probe batch is 8 contexts, so differences of a few percent here are noise].

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.884 (kept form 0.885); thresholds moved 0.280 of their start (kept form 0.270).

## 7. Verdict

- **keep.** Test KL at exactly K 0.2823 at 40,000 contexts: -1.7% against the kept form (0.2872), -14.6% against the baseline (0.3303); final slopes -4.5% (this run) and -3.9% (baseline), under-trained. Next: width 1.0; the width 0.5 on seeds 0 and 1 at 128 and at 64, 32 and 256.

