# Postmortem: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-1.7B, seed 0, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +0.33% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.401 against train_kl_window_mean 0.415 over the last 10% of steps (-3.2%)
- (o) Probe KL 2.3426 before the first update and 0.4010 at the last; training KL +1.4% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 480: spike: one training batch at 2.69 nats against a mean of 0.601 before it
- (o) step 2050: output_share_from_bypass at 90% of its final value
- (o) step 2200: spike: one training batch at 1.15 nats against a mean of 0.466 before it
- (o) step 2500: re-mixing matrix at 90% of its final change
- (o) step 2600: bypass matrix at 90% of its final norm
- (o) step 3500: correction_update_to_weight_ratio under 1e-4 from here on

## 3. Comparison

- (o) **Validation KL at exactly K 0.4156**; top-k + trained correction of this count and seed 0.4209 (-1.3%); the method 0.3650 (+13.8%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.4156 against 0.4209, -1.3%).

## 5. Where the gap comes from

- (o) q has mean norm 0.055 over layers and signs (largest 0.103) and p grew to 1.04 times its starting size (mean size 0.0066), while the re-mixing matrix moved 1.74 from the identity and the bypass has norm 1.62 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 128 kept neurons a layer the sum of p is of order 0.09, so the term writes a vector of norm of order 0.005 (the offset vector's norm: 0.020): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is -1.3% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4160; the method 0.3586 (-13.8% against this run); top-k + trained correction 0.4168. M2 at 128 a layer on Qwen3-1.7B, seed 0; our reading of the rank-1 form.
