# Postmortem: il06-joint-fresh-b1-lr0.0001-K1792-s1

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count +0.2% from K. No non-finite value; 9 spike windows.
- (o) **Under-trained**: validation_kl changes by -4.9% over the last 20% of tokens.
- (o) Validation 0.9% below training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2400 of 5000 [digest e].

## 3. Comparison

- (o) **0.3788 at exactly K** (64 a layer, rate 0.0001, seed 1).
- (o) **Against the baseline at the same count, rate and seed (0.4357): -13.1%** at matched tokens. Final slopes over the last 20% of tokens: -4.9% (this run), -4.3% (baseline).
- (o) Against seed 42 (0.3807): -0.5%.

## 4. Predictions

- Lower than the baseline: **confirmed** (-13.1%).
- Within 2% of seed 42: **confirmed**.

## 5. Where the gap comes from

- (o) By position: 0.469 on positions 1 to 15, 0.356, 0.390, 0.369 after. By token: 0.341 after frequent tokens, 0.411 after rare [logq, final step].
- (o) By layer: 27 to 149 neurons a layer against 64.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.723; the count varies by 428 neurons from token to token.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3766, -12.9% against the baseline on test. Under-trained; read with the other reference runs in the round log.

