# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s0

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5), 128 a layer, seed 0; 20,000 fresh contexts. Mask arms keep K a token on average over tokens. This run's test KL was printed beside its validation KL when the set was read, before these sections were written; nothing was chosen from it. (o) observed.

## 1. Health

- (o) Count -0.8% from K on the probe batch at the end; scale at scoring 0.997.
- (o) No non-finite value; 17 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -4.4% over the last 20% of tokens (top-k: -2.5%).
- (o) Validation 4.8% below training.

## 2. Timeline

- (o) See digest e; as seed 42's.

## 3. Comparison

- (o) **0.3650 at K on average: -13.3% against this seed's top-k with the correction at its chosen rate (0.4209)**, at matched tokens.

## 4. Predictions

- Below this seed's top-k by 10% to 17%: **confirmed** (-13.3%).
- The count ends within 1% of K: **confirmed** (scale 0.997).
- Under-trained: **confirmed**.

## 5. Where the gap comes from

- (o) The count varies by 808 neurons from token to token; share of kept neurons inside own-count top-k 0.881; thresholds moved 0.336 of their start.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.3586: -14.0% against this seed's top-k with the correction (0.4168); slopes -4.4% and -2.5%, both under-trained. The pass rule over three seeds, and the cut-off baseline, are in the round log.
