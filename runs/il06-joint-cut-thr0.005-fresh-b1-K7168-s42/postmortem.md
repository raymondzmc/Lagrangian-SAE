# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K7168-s42

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -0.9% from K at the end of training (7100); the multiplier ends at 0.00510 and the scale for exactly K is 0.995 [digest c, logq].
- (o) No non-finite value; 11 spike windows.
- (o) **Under-trained:** validation_kl changes by -10.5% over the last 20% of tokens (baseline -5.3%).
- (o) Validation 5.7% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 800, the re-mixing matrix at 1900 [digest e].

## 3. Comparison

- (o) **0.2260 at exactly K (256 a layer, seed 42, thresholds' rate 0.005): -13.5% against this seed's baseline (0.2612)** at matched tokens.
- (o) Against the old joint arm at this count and seed (0.2502): -9.7%.

## 4. Predictions

- 15% or more below this seed's baseline: **refuted** (-13.5%).
- Below the old joint arm by more than 2.9%: **confirmed** (-9.7%).
- The count ends within 1% of K: **confirmed** (-0.9%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.196 against 0.222 after frequent tokens, 0.218 against 0.269 after rare ones. By position: 0.308 against 0.399 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 193 to 333 neurons a layer against 256; the count varies by 1120 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.893; the thresholds end between 0.844 and 1.63 (5th to 95th percentile) from a start of 1.

## 7. Verdict

- **keep.** Test KL at exactly K 0.2252 at 40,000 contexts: -12.2% against this seed's baseline (0.2565), -8.3% against the old joint arm; final slopes -10.5% (this run) and -5.3% (baseline) over the last 20% of tokens, both under-trained. The pass rule is applied over the three seeds in the round log.

