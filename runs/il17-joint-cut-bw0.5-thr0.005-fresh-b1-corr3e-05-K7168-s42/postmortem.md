# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s42

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5), 256 a layer, seed 42; 20,000 fresh contexts. Mask arms keep K a token on average over tokens. This run's test KL was printed beside its validation KL when the set was read, before these sections were written; nothing was chosen from it. (o) observed.

## 1. Health

- (o) Count -1.7% from K on the probe batch at the end; scale at scoring 0.996.
- (o) No non-finite value; 5 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -1.0% over the last 20% of tokens (top-k: -5.1%).
- (o) Validation 3.6% below training.

## 2. Timeline

- (o) See digest e; as seed 42's.

## 3. Comparison

- (o) **0.2582 at K on average: -12.5% against this seed's top-k with the correction at its chosen rate (0.2952)**, at matched tokens.

## 4. Predictions

- Below this seed's top-k by 10% to 17%: **confirmed** (-12.5%).
- The count ends within 1% of K: **confirmed** (scale 0.996).
- Under-trained: **confirmed**.

## 5. Where the gap comes from

- (o) The count varies by 1450 neurons from token to token; share of kept neurons inside own-count top-k 0.897; thresholds moved 0.251 of their start.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.2593: -12.3% against this seed's top-k with the correction (0.2958); slopes -1.0% and -5.1%, both under-trained. The pass rule over three seeds, and the cut-off baseline, are in the round log.
