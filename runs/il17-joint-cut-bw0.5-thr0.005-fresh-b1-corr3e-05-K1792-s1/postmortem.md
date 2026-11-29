# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s1

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5), 64 a layer, seed 1; 20,000 fresh contexts. Mask arms keep K a token on average over tokens. This run's test KL was printed beside its validation KL when the set was read, before these sections were written; nothing was chosen from it. (o) observed.

## 1. Health

- (o) Count -3.0% from K on the probe batch at the end; scale at scoring 0.993.
- (o) No non-finite value; 0 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -1.5% over the last 20% of tokens (top-k: -5.8%).
- (o) Validation 2.7% below training.

## 2. Timeline

- (o) See digest e; as seed 42's.

## 3. Comparison

- (o) **0.4621 at K on average: -18.8% against this seed's top-k with the correction at its chosen rate (0.5688)**, at matched tokens.

## 4. Predictions

- Below this seed's top-k by 10% to 17%: **refuted** (-18.8%).
- The count ends within 1% of K: **confirmed** (scale 0.993).
- Under-trained: **confirmed**.

## 5. Where the gap comes from

- (o) The count varies by 468 neurons from token to token; share of kept neurons inside own-count top-k 0.864; thresholds moved 0.414 of their start.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.4635: -18.3% against this seed's top-k with the correction (0.5672); slopes -1.5% and -5.8%, both under-trained. The pass rule over three seeds, and the cut-off baseline, are in the round log.
