# Postmortem: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K2304-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-8B, seed 0, 64 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 2304 against K 2304, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.27% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.699 against train_kl_window_mean 0.735 over the last 10% of steps (-5.0%)
- (o) Probe KL 5.9146 before the first update and 0.6933 at the last; training KL +0.0% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1350: output_share_from_bypass at 90% of its final value
- (o) step 1450: spike: one training batch at 2.96 nats against a mean of 1.06 before it
- (o) step 2100: re-mixing matrix at 90% of its final change
- (o) step 2100: bypass matrix at 90% of its final norm
- (o) step 3550: spike: one training batch at 2.65 nats against a mean of 0.790 before it
- (o) step 4200: spike: one training batch at 2.20 nats against a mean of 0.758 before it

## 3. Comparison

- (o) **Validation KL at exactly K 0.7346**; top-k + trained correction of this count and seed 0.7240 (+1.5%); the method 0.6484 (+13.3%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.7346 against 0.7240, +1.5%).

## 5. Where the gap comes from

- (o) q has mean norm 0.073 over layers and signs (largest 0.083) and p grew to 1.02 times its starting size (mean size 0.0046), while the re-mixing matrix moved 4.72 from the identity and the bypass has norm 4.24 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 64 kept neurons a layer the sum of p is of order 0.04, so the term writes a vector of norm of order 0.003 (the offset vector's norm: 0.030): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is +1.5% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.7326; the method 0.6438 (-12.1% against this run); top-k + trained correction 0.7218. M2 at 64 a layer on Qwen3-8B, seed 0; our reading of the rank-1 form.
