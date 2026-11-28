# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K1792-s0

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -2.0% from K at the end of training (1757); the multiplier ends at 0.0200 and the scale for exactly K is 0.989 [digest c, logq].
- (o) No non-finite value; 8 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.8% over the last 20% of tokens (baseline -4.2%).
- (o) Validation 2.4% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1200, the re-mixing matrix at 2150 [digest e].

## 3. Comparison

- (o) **0.3673 at exactly K (64 a layer, seed 0, thresholds' rate 0.005): -15.3% against this seed's baseline (0.4337)** at matched tokens.
- (o) Against the old joint arm at this count and seed (0.3809): -3.6%.

## 4. Predictions

- 15% or more below this seed's baseline: **confirmed** (-15.3%).
- Below the old joint arm by more than 2.9%: **confirmed** (-3.6%).
- The count ends within 1% of K: **refuted** (-2.0%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.327 against 0.372 after frequent tokens, 0.390 against 0.471 after rare ones. By position: 0.446 against 0.594 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 30 to 137 neurons a layer against 64; the count varies by 401 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.861; the thresholds end between 0.771 and 1.66 (5th to 95th percentile) from a start of 1.
- (o) The count ends 2.0% under K with the multiplier at 0.0200: the control that only bounds the count from above leaves part of the budget unused at the end, and the scoring makes it up with a scale the run was not trained at.

## 7. Verdict

- **keep.** Test KL at exactly K 0.3667 at 40,000 contexts: -15.2% against this seed's baseline (0.4326), -3.3% against the old joint arm; final slopes -4.8% (this run) and -4.2% (baseline) over the last 20% of tokens, both under-trained. The pass rule is applied over the three seeds in the round log.

