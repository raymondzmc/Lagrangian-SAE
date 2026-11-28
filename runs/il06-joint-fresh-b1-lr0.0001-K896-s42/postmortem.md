# Postmortem: il06-joint-fresh-b1-lr0.0001-K896-s42

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.5% from K. No non-finite value; 3 spike windows.
- (o) **Under-trained**: validation_kl changes by -4.0% over the last 20% of tokens.
- (o) Validation 0.4% above training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2450 of 5000 [digest e].

## 3. Comparison

- (o) **0.4677 at exactly K** (32 a layer, rate 0.0001, seed 42).
- (o) **Against the baseline at the same count, rate and seed (0.5481): -14.7%** at matched tokens. Final slopes over the last 20% of tokens: -4.0% (this run), -3.8% (baseline).

## 4. Predictions

- Lower than the baseline: **confirmed** (-14.7%).

## 5. Where the gap comes from

- (o) By position: 0.551 on positions 1 to 15, 0.441, 0.502, 0.450 after. By token: 0.440 after frequent tokens, 0.492 after rare [logq, final step].
- (o) By layer: 13 to 89 neurons a layer against 32.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.641; the count varies by 321 neurons from token to token.

## 7. Verdict

- **reference.** Test KL at exactly K 0.4676, -13.6% against the baseline on test. Under-trained; read with the other reference runs in the round log.

