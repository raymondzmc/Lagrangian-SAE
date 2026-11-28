# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K3584-s0

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -1.9% from K at the end of training (3514); the multiplier ends at 0.0226 and the scale for exactly K is 0.988 [digest c, logq].
- (o) No non-finite value; 10 spike windows.
- (o) **Under-trained:** validation_kl changes by -7.2% over the last 20% of tokens (baseline -6.6%).
- (o) Validation 4.2% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1100, the re-mixing matrix at 1900 [digest e].

## 3. Comparison

- (o) **0.2893 at exactly K (128 a layer, seed 0, thresholds' rate 0.005): -14.4% against this seed's baseline (0.3379)** at matched tokens.

## 4. Predictions

- 15% or more below this seed's baseline: **refuted** (-14.4%).
- The count ends within 1% of K: **refuted** (-1.9%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.261 against 0.291 after frequent tokens, 0.297 against 0.358 after rare ones. By position: 0.347 against 0.450 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 78 to 214 neurons a layer against 128; the count varies by 677 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.882; the thresholds end between 0.786 and 1.60 (5th to 95th percentile) from a start of 1.
- (o) The count ends 1.9% under K with the multiplier at 0.0226: the control that only bounds the count from above leaves part of the budget unused at the end, and the scoring makes it up with a scale the run was not trained at.

## 7. Verdict

- **keep.** Test KL at exactly K 0.2880 at 40,000 contexts: -14.3% against this seed's baseline (0.3359); final slopes -7.2% (this run) and -6.6% (baseline) over the last 20% of tokens, both under-trained. The pass rule is applied over the three seeds in the round log.

