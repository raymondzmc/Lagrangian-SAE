# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b8-corr3e-05-K3584-s42

Amendment 2, F: the frozen form at 160,000 fresh contexts (eight times this model's budget), 128 a layer, seed 42, Qwen3-1.7B, the correction at 3e-5. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred. One seed: the data order alone moves a run on this model by up to 4.7%.

## 1. Health

- (o) Count -1.8% from K on the probe batch at the end; the scale at scoring is 0.997 [digest c, d].
- (o) No non-finite value; 87 of 839 windows hold a spike.
- (o) validation_kl changes by -0.3% over the last 10% of steps: the digest's rule reads "not still improving". (i) This is the end of a cosine schedule, not convergence; no second rate was run at this length, so it is not called converged (verdict rule C).
- (o) Validation 2.2% below training.

## 2. Timeline

- (o) See digest e.

## 3. Comparison

- (o) **0.2705 at K on average: -13.3% against top-k with the correction at the same tokens (0.3119).** At 20,000 contexts: 0.3487 against 0.4049, -13.9%.
- (o) -22.4% against its own 20,000-context run.

## 4. Predictions

- Below top-k at the same tokens by about the 13.9% of 20,000 contexts: **confirmed** (-13.3%).
- Far below its own 20,000-context value: **confirmed** (-22.4%).

## 5. Where the gap comes from

- (o) Not broken down further.

## 6. Surprises

- (o) Top-k is still falling at the end (-1.9% over the last 10% of steps) while this run has flattened: with more text the gap may narrow. Not tested.

## 7. Verdict

- **keep.** Test KL 0.2694 at 160,000 contexts: -14.1% against top-k with the correction (0.3137); at 20,000 contexts -13.9%. The lead at 128 a layer holds with eight times the text on this model and stays under 15%.
