# Postmortem: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s42

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-1.7B, seed 42, 64 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1792 against K 1792, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.54% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.504 against train_kl_window_mean 0.555 over the last 10% of steps (-9.3%)
- (o) Probe KL 4.9727 before the first update and 0.4950 at the last; training KL -1.9% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2150: output_share_from_bypass at 90% of its final value
- (o) step 2150: spike: one training batch at 1.91 nats against a mean of 0.672 before it
- (o) step 2350: spike: one training batch at 1.83 nats against a mean of 0.673 before it
- (o) step 2400: re-mixing matrix at 90% of its final change
- (o) step 2550: bypass matrix at 90% of its final norm
- (o) step 3200: spike: one training batch at 2.18 nats against a mean of 0.628 before it

## 3. Comparison

- (o) **Validation KL at exactly K 0.5501**; top-k + trained correction of this count and seed 0.5480 (+0.4%); the method 0.4727 (+16.4%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.5501 against 0.5480, +0.4%).

## 5. Where the gap comes from

- (o) q has mean norm 0.128 over layers and signs (largest 0.528) and p grew to 1.17 times its starting size (mean size 0.0075), while the re-mixing matrix moved 5.05 from the identity and the bypass has norm 4.56 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 64 kept neurons a layer the sum of p is of order 0.07, so the term writes a vector of norm of order 0.009 (the offset vector's norm: 0.037): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is +0.4% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5476; the method 0.4726 (-13.7% against this run); top-k + trained correction 0.5475. M2 at 64 a layer on Qwen3-1.7B, seed 42; our reading of the rank-1 form.
