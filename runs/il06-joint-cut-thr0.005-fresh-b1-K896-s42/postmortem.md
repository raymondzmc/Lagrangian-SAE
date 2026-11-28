# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K896-s42

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -2.0% from K at the end of training (878); the multiplier ends at 0 and the scale for exactly K is 0.991 [digest c, logq].
- (o) No non-finite value; 3 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.6% over the last 20% of tokens (baseline -3.8%).
- (o) Validation 0.8% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1200, the re-mixing matrix at 2450 [digest e].

## 3. Comparison

- (o) **0.4619 at exactly K (32 a layer, seed 42, thresholds' rate 0.005): -15.7% against this seed's baseline (0.5481)** at matched tokens.
- (o) Against the old joint arm at this count and seed (0.4677): -1.2%.

## 4. Predictions

- 15% or more below this seed's baseline: **confirmed** (-15.7%).
- Below the old joint arm by more than 2.9%: **refuted** (-1.2%).
- The count ends within 1% of K: **refuted** (-2.0%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.421 against 0.467 after frequent tokens, 0.481 against 0.586 after rare ones. By position: 0.582 against 0.675 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 11 to 77 neurons a layer against 32; the count varies by 231 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.825; the thresholds end between 0.767 and 1.74 (5th to 95th percentile) from a start of 1.
- (o) The count ends 2.0% under K with the multiplier at 0: the control that only bounds the count from above leaves part of the budget unused at the end, and the scoring makes it up with a scale the run was not trained at.

## 7. Verdict

- **keep.** Test KL at exactly K 0.4586 at 40,000 contexts: -15.3% against this seed's baseline (0.5413), -1.9% against the old joint arm; final slopes -4.6% (this run) and -3.8% (baseline) over the last 20% of tokens, both under-trained. The pass rule is applied over the three seeds in the round log.

