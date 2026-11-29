# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42

Amendment 2, D: the frozen form on Qwen3-1.7B, 64 a layer, seed 42, the correction at 3e-05; 20,000 fresh contexts, two half-batches of 2 contexts an update. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -1.7% from K on the probe batch at the end; scale at scoring 0.998; the multiplier ends at 0.0796.
- (o) No non-finite value; 0 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -2.9% over the last 20% of tokens (top-k at its rate: -7.2%).
- (o) Validation 7.0% below training.

## 2. Timeline

- (o) See digest e; thresholds and correction train together from the first step, as on Qwen3-0.6B.

## 3. Comparison

- (o) **0.4727 at K on average: -13.7% against top-k with the correction at its chosen rate (0.5480), -16.9% against top-k at this rate (0.5689)**, at matched tokens.
- (o) The grid at this count: 1e-05: 0.5295, 3e-05: 0.4727, 0.0001: 0.4993, 0.0003: 0.6243. Best: 3e-05.
- (o) One seed: the data order alone moves a run on this model by up to 4.7%, so a difference under 14% is not distinguishable here.

## 4. Predictions

- The count ends within 1% of K: **confirmed** (scale 0.998).
- Below top-k with the correction at the same rate: **confirmed** (-16.9%).
- The best rate is 3e-5 or 1e-4: **confirmed** (3e-05).
- Spike windows at 1e-4 and 3e-4: this run has 0.

## 5. Where the gap comes from

- (o) The count varies by 492 neurons from token to token; share of kept neurons inside own-count top-k 0.863; thresholds moved 0.395 of their start.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.4726: -13.7% against top-k with the correction at its chosen rate (0.5475); slopes -2.9% and -7.2%, both under-trained. The frozen form's rate on this model, chosen on validation; seeds 0 and 1 follow.

