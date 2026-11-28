# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K1792-s1

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.3% from K at the end of training (1787); the multiplier ends at 0.0762 and the scale for exactly K is 0.997 [digest c, logq].
- (o) No non-finite value; 9 spike windows.
- (o) **Under-trained:** validation_kl changes by -2.5% over the last 20% of tokens (baseline -4.3%).
- (o) Validation 0.6% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1150, the re-mixing matrix at 2250 [digest e].

## 3. Comparison

- (o) **0.3644 at exactly K (64 a layer, seed 1, thresholds' rate 0.005): -16.4% against this seed's baseline (0.4357)** at matched tokens.
- (o) Against the old joint arm at this count and seed (0.3788): -3.8%.

## 4. Predictions

- 15% or more below this seed's baseline: **confirmed** (-16.4%).
- Below the old joint arm by more than 2.9%: **confirmed** (-3.8%).
- The count ends within 1% of K: **confirmed** (-0.3%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.333 against 0.374 after frequent tokens, 0.384 against 0.479 after rare ones. By position: 0.421 against 0.549 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 32 to 135 neurons a layer against 64; the count varies by 397 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.861; the thresholds end between 0.758 and 1.62 (5th to 95th percentile) from a start of 1.

## 7. Verdict

- **keep.** Test KL at exactly K 0.3616 at 40,000 contexts: -16.3% against this seed's baseline (0.4323), -4.0% against the old joint arm; final slopes -2.5% (this run) and -4.3% (baseline) over the last 20% of tokens, both under-trained. The pass rule is applied over the three seeds in the round log.

