# Postmortem: il06-joint-fresh-b1-lr0.0001-K7168-s42

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.3% from K. No non-finite value; 9 spike windows.
- (o) **Under-trained**: validation_kl changes by -5.8% over the last 20% of tokens.
- (o) Validation 2.4% below training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2050 of 5000 [digest e].

## 3. Comparison

- (o) **0.2502 at exactly K** (256 a layer, rate 0.0001, seed 42).
- (o) **Against the baseline at the same count, rate and seed (0.2612): -4.2%** at matched tokens. Final slopes over the last 20% of tokens: -5.8% (this run), -5.3% (baseline).

## 4. Predictions

- Lower than the baseline: **confirmed** (-4.2%).

## 5. Where the gap comes from

- (o) By position: 0.323 on positions 1 to 15, 0.214, 0.243, 0.236 after. By token: 0.225 after frequent tokens, 0.251 after rare [logq, final step].
- (o) By layer: 170 to 403 neurons a layer against 256.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.740; the count varies by 1010 neurons from token to token.

## 7. Verdict

- **reference.** Test KL at exactly K 0.2455, -4.3% against the baseline on test. Under-trained; read with the other reference runs in the round log.

