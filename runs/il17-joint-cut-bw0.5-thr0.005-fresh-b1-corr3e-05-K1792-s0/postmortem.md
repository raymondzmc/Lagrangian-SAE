# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s0

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5), 64 a layer, seed 0; 20,000 fresh contexts. Mask arms keep K a token on average over tokens. This run's test KL was printed beside its validation KL when the set was read, before these sections were written; nothing was chosen from it. (o) observed.

## 1. Health

- (o) Count -2.1% from K on the probe batch at the end; scale at scoring 0.997.
- (o) No non-finite value; 3 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -0.4% over the last 20% of tokens (top-k: -7.2%).
- (o) Validation 5.4% below training.

## 2. Timeline

- (o) See digest e; as seed 42's.

## 3. Comparison

- (o) **0.4743 at K on average: -17.3% against this seed's top-k with the correction at its chosen rate (0.5739)**, at matched tokens.

## 4. Predictions

- Below this seed's top-k by 10% to 17%: **refuted** (-17.3%).
- The count ends within 1% of K: **confirmed** (scale 0.997).
- Under-trained: **confirmed**.

## 5. Where the gap comes from

- (o) The count varies by 480 neurons from token to token; share of kept neurons inside own-count top-k 0.860; thresholds moved 0.377 of their start.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.4761: -17.2% against this seed's top-k with the correction (0.5748); slopes -0.4% and -7.2%, both under-trained. The pass rule over three seeds, and the cut-off baseline, are in the round log.
