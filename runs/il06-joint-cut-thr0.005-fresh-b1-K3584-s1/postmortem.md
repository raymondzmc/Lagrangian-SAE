# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K3584-s1

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.7% from K at the end of training (3559); the multiplier ends at 0.0611 and the scale for exactly K is 0.995 [digest c, logq].
- (o) No non-finite value; 10 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.4% over the last 20% of tokens (baseline -5.8%).
- (o) Validation 2.3% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 700, the re-mixing matrix at 2050 [digest e].

## 3. Comparison

- (o) **0.2909 at exactly K (128 a layer, seed 1, thresholds' rate 0.005): -11.9% against this seed's baseline (0.3302)** at matched tokens.

## 4. Predictions

- 15% or more below this seed's baseline: **refuted** (-11.9%).
- The count ends within 1% of K: **confirmed** (-0.7%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.271 against 0.284 after frequent tokens, 0.301 against 0.353 after rare ones. By position: 0.405 against 0.456 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 80 to 213 neurons a layer against 128; the count varies by 667 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.884; the thresholds end between 0.797 and 1.61 (5th to 95th percentile) from a start of 1.

## 7. Verdict

- **keep.** Test KL at exactly K 0.2906 at 40,000 contexts: -11.6% against this seed's baseline (0.3287); final slopes -4.4% (this run) and -5.8% (baseline) over the last 20% of tokens, both under-trained. The pass rule is applied over the three seeds in the round log.

