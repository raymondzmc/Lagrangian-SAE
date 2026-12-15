# Postmortem: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K1152-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-8B, seed 0, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1152 against K 1152, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.35% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.811 against train_kl_window_mean 0.881 over the last 10% of steps (-7.9%)
- (o) Probe KL 6.2401 before the first update and 0.7882 at the last; training KL +0.3% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 850: spike: one training batch at 3.32 nats against a mean of 1.27 before it
- (o) step 1300: output_share_from_bypass at 90% of its final value
- (o) step 2100: re-mixing matrix at 90% of its final change
- (o) step 2100: bypass matrix at 90% of its final norm
- (o) step 2950: spike: one training batch at 2.59 nats against a mean of 1.02 before it
- (o) step 4200: spike: one training batch at 3.29 nats against a mean of 0.895 before it

## 3. Comparison

- (o) **Validation KL at exactly K 0.8777**; top-k + trained correction of this count and seed 0.8765 (+0.1%); the method 0.7769 (+13.0%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.8777 against 0.8765, +0.1%).

## 5. Where the gap comes from

- (o) q has mean norm 0.075 over layers and signs (largest 0.090) and p grew to 1.02 times its starting size (mean size 0.0046), while the re-mixing matrix moved 4.83 from the identity and the bypass has norm 4.33 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 32 kept neurons a layer the sum of p is of order 0.03, so the term writes a vector of norm of order 0.002 (the offset vector's norm: 0.030): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is +0.1% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.8774; the method 0.7745 (-11.7% against this run); top-k + trained correction 0.8757. M2 at 32 a layer on Qwen3-8B, seed 0; our reading of the rank-1 form.
