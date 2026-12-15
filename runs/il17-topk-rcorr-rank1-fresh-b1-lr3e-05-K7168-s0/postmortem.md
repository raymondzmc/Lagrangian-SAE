# Postmortem: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-1.7B, seed 0, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by -0.46% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.287 against train_kl_window_mean 0.293 over the last 10% of steps (-2.0%)
- (o) Probe KL 1.1514 before the first update and 0.2909 at the last; training KL +2.1% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 950: spike: one training batch at 0.753 nats against a mean of 0.372 before it
- (o) step 1500: spike: one training batch at 0.772 nats against a mean of 0.358 before it
- (o) step 1700: output_share_from_bypass at 90% of its final value
- (o) step 2200: re-mixing matrix at 90% of its final change
- (o) step 2250: bypass matrix at 90% of its final norm
- (o) step 3700: correction_update_to_weight_ratio under 1e-4 from here on

## 3. Comparison

- (o) **Validation KL at exactly K 0.2923**; top-k + trained correction of this count and seed 0.2924 (-0.0%); the method 0.2607 (+12.1%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.2923 against 0.2924, -0.0%).

## 5. Where the gap comes from

- (o) q has mean norm 0.046 over layers and signs (largest 0.060) and p grew to 1.02 times its starting size (mean size 0.0065), while the re-mixing matrix moved 2.08 from the identity and the bypass has norm 2.00 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 256 kept neurons a layer the sum of p is of order 0.12, so the term writes a vector of norm of order 0.006 (the offset vector's norm: 0.023): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is -0.0% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.2932; the method 0.2613 (-10.9% against this run); top-k + trained correction 0.2934. M2 at 256 a layer on Qwen3-1.7B, seed 0; our reading of the rank-1 form.
