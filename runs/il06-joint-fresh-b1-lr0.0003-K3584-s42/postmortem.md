# Postmortem: il06-joint-fresh-b1-lr0.0003-K3584-s42

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.9% from K. No non-finite value; 11 spike windows.
- (o) **Under-trained**: validation_kl changes by -7.0% over the last 20% of tokens.
- (o) Validation 0.4% below training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2200 of 5000 [digest e].

## 3. Comparison

- (o) **0.3710 at exactly K** (128 a layer, rate 0.0003, seed 42).
- (o) **Against the baseline at the same count, rate and seed (0.4018): -7.7%** at matched tokens. Final slopes over the last 20% of tokens: -7.0% (this run), -7.5% (baseline).

## 4. Predictions

- Lower than the baseline: **confirmed** (-7.7%).

## 5. Where the gap comes from

- (o) By position: 0.524 on positions 1 to 15, 0.337, 0.399, 0.329 after. By token: 0.322 after frequent tokens, 0.394 after rare [logq, final step].
- (o) By layer: 65 to 238 neurons a layer against 128.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.744; the count varies by 615 neurons from token to token.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3647, -7.9% against the baseline on test. Under-trained; read with the other reference runs in the round log.

