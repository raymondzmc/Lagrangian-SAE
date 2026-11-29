# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr0.0003-K3584-s42

Amendment 2, D: the frozen form on Qwen3-1.7B, 128 a layer, seed 42, the correction at 0.0003; 20,000 fresh contexts, two half-batches of 2 contexts an update. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -8.1% from K on the probe batch at the end; scale at scoring 0.962; the multiplier ends at 0.0109.
- (o) No non-finite value; 25 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -11.8% over the last 20% of tokens (top-k at its rate: -5.4%).
- (o) Validation 4.8% below training.

## 2. Timeline

- (o) See digest e; thresholds and correction train together from the first step, as on Qwen3-0.6B.

## 3. Comparison

- (o) **0.5674 at K on average: +40.1% against top-k with the correction at its chosen rate (0.4049), -4.4% against top-k at this rate (0.5933)**, at matched tokens.
- (o) The grid at this count: 1e-05: 0.3829, 3e-05: 0.3487, 0.0001: 0.4135, 0.0003: 0.5674. Best: 3e-05.
- (o) One seed: the data order alone moves a run on this model by up to 4.7%, so a difference under 14% is not distinguishable here.

## 4. Predictions

- The count ends within 1% of K: **refuted** (scale 0.962).
- Below top-k with the correction at the same rate: **confirmed** (-4.4%).
- The best rate is 3e-5 or 1e-4: **confirmed** (3e-05).
- Spike windows at 1e-4 and 3e-4: this run has 25.

## 5. Where the gap comes from

- (o) The count varies by 642 neurons from token to token; share of kept neurons inside own-count top-k 0.906; thresholds moved 0.662 of their start.

## 6. Surprises

- (o) At 1e-4 and 3e-4 the count ends 2% to 5% under K (scale 0.946 to 0.983): the one-sided control leaves budget unused when the correction's rate is high.

## 7. Verdict

- **reference.** Test KL 0.5588: +37.5% against top-k with the correction at its chosen rate (0.4063); slopes -11.8% and -5.4%, both under-trained. Not the rate used.

