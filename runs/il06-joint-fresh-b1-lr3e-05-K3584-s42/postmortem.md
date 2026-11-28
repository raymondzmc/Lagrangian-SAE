# Postmortem: il06-joint-fresh-b1-lr3e-05-K3584-s42

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.5% from K. No non-finite value; 0 spike windows.
- (o) **Under-trained**: validation_kl changes by -4.1% over the last 20% of tokens.
- (o) Validation 5.5% below training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2550 of 5000 [digest e].

## 3. Comparison

- (o) **0.3148 at exactly K** (128 a layer, rate 3e-05, seed 42).
- (o) **Against the baseline at the same count, rate and seed (0.3383): -6.9%** at matched tokens. Final slopes over the last 20% of tokens: -4.1% (this run), -0.2% (baseline).

## 4. Predictions

- Lower than the baseline: **confirmed** (-6.9%).

## 5. Where the gap comes from

- (o) By position: 0.400 on positions 1 to 15, 0.293, 0.306, 0.285 after. By token: 0.273 after frequent tokens, 0.322 after rare [logq, final step].
- (o) By layer: 66 to 239 neurons a layer against 128.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.765; the count varies by 690 neurons from token to token.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3136, -6.9% against the baseline on test. Under-trained; read with the other reference runs in the round log.

