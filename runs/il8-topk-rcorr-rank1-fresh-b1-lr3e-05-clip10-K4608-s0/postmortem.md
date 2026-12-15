# Postmortem: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K4608-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-8B, seed 0, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 4608 against K 4608, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 17 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.10% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.537 against train_kl_window_mean 0.597 over the last 10% of steps (-10.1%)
- (o) Probe KL 5.4963 before the first update and 0.5283 at the last; training KL +0.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1200: output_share_from_bypass at 90% of its final value
- (o) step 2050: bypass matrix at 90% of its final norm
- (o) step 2100: re-mixing matrix at 90% of its final change
- (o) step 3200: spike: one training batch at 2.21 nats against a mean of 0.690 before it
- (o) step 3650: spike: one training batch at 2.83 nats against a mean of 0.669 before it
- (o) step 5000: best validation_kl on the probe batch: 0.528 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.5926**; top-k + trained correction of this count and seed 0.5919 (+0.1%); the method 0.5444 (+8.8%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.5926 against 0.5919, +0.1%).

## 5. Where the gap comes from

- (o) q has mean norm 0.072 over layers and signs (largest 0.079) and p grew to 1.02 times its starting size (mean size 0.0046), while the re-mixing matrix moved 4.63 from the identity and the bypass has norm 4.18 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 128 kept neurons a layer the sum of p is of order 0.06, so the term writes a vector of norm of order 0.004 (the offset vector's norm: 0.030): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is +0.1% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5935; the method 0.5423 (-8.6% against this run); top-k + trained correction 0.5915. M2 at 128 a layer on Qwen3-8B, seed 0; our reading of the rank-1 form.
