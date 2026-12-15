# Postmortem: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-1.7B, seed 0, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.59% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.659 against train_kl_window_mean 0.713 over the last 10% of steps (-7.5%)
- (o) Probe KL 7.3882 before the first update and 0.6512 at the last; training KL +0.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1150: spike: one training batch at 2.79 nats against a mean of 0.926 before it
- (o) step 2250: output_share_from_bypass at 90% of its final value
- (o) step 2600: re-mixing matrix at 90% of its final change
- (o) step 2750: bypass matrix at 90% of its final norm
- (o) step 3650: spike: one training batch at 2.34 nats against a mean of 0.773 before it
- (o) step 4900: best validation_kl on the probe batch: 0.651 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.7154**; top-k + trained correction of this count and seed 0.7174 (-0.3%); the method 0.6351 (+12.6%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.7154 against 0.7174, -0.3%).

## 5. Where the gap comes from

- (o) q has mean norm 0.120 over layers and signs (largest 0.374) and p grew to 1.16 times its starting size (mean size 0.0074), while the re-mixing matrix moved 5.06 from the identity and the bypass has norm 4.72 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 32 kept neurons a layer the sum of p is of order 0.05, so the term writes a vector of norm of order 0.006 (the offset vector's norm: 0.035): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is -0.3% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.7111; the method 0.6318 (-11.2% against this run); top-k + trained correction 0.7156. M2 at 32 a layer on Qwen3-1.7B, seed 0; our reading of the rank-1 form.
