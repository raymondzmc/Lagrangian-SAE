# Postmortem: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s1

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-1.7B, seed 1, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by -0.68% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.379 against train_kl_window_mean 0.407 over the last 10% of steps (-6.7%)
- (o) Probe KL 2.3292 before the first update and 0.3817 at the last; training KL -1.3% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2000: spike: one training batch at 0.935 nats against a mean of 0.451 before it
- (o) step 2050: output_share_from_bypass at 90% of its final value
- (o) step 2450: re-mixing matrix at 90% of its final change
- (o) step 2600: bypass matrix at 90% of its final norm
- (o) step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- (o) step 4850: spike: one training batch at 0.822 nats against a mean of 0.401 before it

## 3. Comparison

- (o) **Validation KL at exactly K 0.4011**; top-k + trained correction of this count and seed 0.4026 (-0.4%); the method 0.3515 (+14.1%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.4011 against 0.4026, -0.4%).

## 5. Where the gap comes from

- (o) q has mean norm 0.049 over layers and signs (largest 0.071) and p grew to 1.02 times its starting size (mean size 0.0065), while the re-mixing matrix moved 1.97 from the identity and the bypass has norm 1.85 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 128 kept neurons a layer the sum of p is of order 0.09, so the term writes a vector of norm of order 0.004 (the offset vector's norm: 0.021): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is -0.4% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4043; the method 0.3526 (-12.8% against this run); top-k + trained correction 0.4047. M2 at 128 a layer on Qwen3-1.7B, seed 1; our reading of the rank-1 form.
