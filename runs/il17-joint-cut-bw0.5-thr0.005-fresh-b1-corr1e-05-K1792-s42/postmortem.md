# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr1e-05-K1792-s42

Amendment 2, D: the frozen form on Qwen3-1.7B, 64 a layer, seed 42, the correction at 1e-05; 20,000 fresh contexts, two half-batches of 2 contexts an update. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -2.2% from K on the probe batch at the end; scale at scoring 1.001; the multiplier ends at 0.131.
- (o) No non-finite value; 1 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by +0.3% over the last 20% of tokens (top-k at its rate: -7.2%).
- (o) Validation 0.4% below training.

## 2. Timeline

- (o) See digest e; thresholds and correction train together from the first step, as on Qwen3-0.6B.

## 3. Comparison

- (o) **0.5295 at K on average: -3.4% against top-k with the correction at its chosen rate (0.5480), -18.8% against top-k at this rate (0.6523)**, at matched tokens.
- (o) The grid at this count: 1e-05: 0.5295, 3e-05: 0.4727, 0.0001: 0.4993, 0.0003: 0.6243. Best: 3e-05.
- (o) One seed: the data order alone moves a run on this model by up to 4.7%, so a difference under 14% is not distinguishable here.

## 4. Predictions

- The count ends within 1% of K: **confirmed** (scale 1.001).
- Below top-k with the correction at the same rate: **confirmed** (-18.8%).
- The best rate is 3e-5 or 1e-4: **confirmed** (3e-05).
- Spike windows at 1e-4 and 3e-4: this run has 1.

## 5. Where the gap comes from

- (o) The count varies by 511 neurons from token to token; share of kept neurons inside own-count top-k 0.847; thresholds moved 0.378 of their start.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **reference.** Test KL 0.5280: -3.6% against top-k with the correction at its chosen rate (0.5475); slopes +0.3% and -7.2%, both under-trained. Not the rate used.

