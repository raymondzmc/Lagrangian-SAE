# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s42

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5), 32 a layer, seed 42; 20,000 fresh contexts. Mask arms keep K a token on average over tokens. This run's test KL was printed beside its validation KL when the set was read, before these sections were written; nothing was chosen from it. (o) observed.

## 1. Health

- (o) Count -2.6% from K on the probe batch at the end; scale at scoring 1.001.
- (o) No non-finite value; 2 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -3.9% over the last 20% of tokens (top-k: -4.6%).
- (o) Validation 1.6% below training.

## 2. Timeline

- (o) See digest e; as seed 42's.

## 3. Comparison

- (o) **0.6305 at K on average: -11.5% against this seed's top-k with the correction at its chosen rate (0.7120)**, at matched tokens.

## 4. Predictions

- Below this seed's top-k by 10% to 17%: **confirmed** (-11.5%).
- The count ends within 1% of K: **confirmed** (scale 1.001).
- Under-trained: **confirmed**.

## 5. Where the gap comes from

- (o) The count varies by 270 neurons from token to token; share of kept neurons inside own-count top-k 0.819; thresholds moved 0.359 of their start.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.6288: -11.2% against this seed's top-k with the correction (0.7084); slopes -3.9% and -4.6%, both under-trained. The pass rule over three seeds, and the cut-off baseline, are in the round log.
