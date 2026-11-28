# Postmortem: il06-joint-cut-thr0.005-fresh-b1-K3584-s42

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count -1.2% from K at the end of training (3541); the multiplier ends at 0 and the scale for exactly K is 0.992 [digest c, logq].
- (o) No non-finite value; 10 spike windows.
- (o) **Under-trained:** validation_kl changes by -3.8% over the last 20% of tokens (baseline -3.9%).
- (o) Validation 3.9% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 900, the re-mixing matrix at 2100 [digest e].

## 3. Comparison

- (o) **0.2898 at exactly K (128 a layer, seed 42, thresholds' rate 0.005): -13.2% against this seed's baseline (0.3339)** at matched tokens.
- (o) Against the old joint arm at this count and seed (0.3001): -3.5%.

## 4. Predictions

- 15% or more below this seed's baseline: **refuted** (-13.2%).
- Below the old joint arm by more than 2.9%: **confirmed** (-3.5%).
- The count ends within 1% of K: **refuted** (-1.2%).

## 5. Where the gap comes from

- (o) By token against the baseline: 0.257 against 0.289 after frequent tokens, 0.295 against 0.345 after rare ones. By position: 0.370 against 0.457 on positions 1 to 15 [logq, step 5000].
- (o) By layer: 79 to 217 neurons a layer against 128; the count varies by 655 from token to token.

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 0.885; the thresholds end between 0.801 and 1.62 (5th to 95th percentile) from a start of 1.
- (o) The count ends 1.2% under K with the multiplier at 0: the control that only bounds the count from above leaves part of the budget unused at the end, and the scoring makes it up with a scale the run was not trained at.

## 7. Verdict

- **keep.** Test KL at exactly K 0.2872 at 40,000 contexts: -13.1% against this seed's baseline (0.3303), -3.8% against the old joint arm; final slopes -3.8% (this run) and -3.9% (baseline) over the last 20% of tokens, both under-trained. The pass rule is applied over the three seeds in the round log.

