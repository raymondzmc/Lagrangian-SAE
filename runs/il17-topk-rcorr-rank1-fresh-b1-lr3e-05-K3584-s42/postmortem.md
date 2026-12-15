# Postmortem: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s42

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), Qwen3-1.7B, seed 42, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.05% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.384 against train_kl_window_mean 0.411 over the last 10% of steps (-6.5%)
- (o) Probe KL 2.4046 before the first update and 0.3859 at the last; training KL -0.7% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 2150: output_share_from_bypass at 90% of its final value
- (o) step 2450: re-mixing matrix at 90% of its final change
- (o) step 2600: bypass matrix at 90% of its final norm
- (o) step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- (o) step 4900: best validation_kl on the probe batch: 0.380 nats
- (o) step 5000: kept set never stops changing (final rate 0.240 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.4074**; top-k + trained correction of this count and seed 0.4049 (+0.6%); the method 0.3487 (+16.9%).

## 4. Predictions

- Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **inside** (0.4074 against 0.4049, +0.6%).

## 5. Where the gap comes from

- (o) q has mean norm 0.053 over layers and signs (largest 0.121) and p grew to 1.04 times its starting size (mean size 0.0066), while the re-mixing matrix moved 1.82 from the identity and the bypass has norm 1.71 (`rank1-norms.json`, read from the checkpoint on the cluster).
- (i) With 128 kept neurons a layer the sum of p is of order 0.09, so the term writes a vector of norm of order 0.005 (the offset vector's norm: 0.021): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.

## 6. Surprises

- (o) Validation KL at exactly K is +0.6% against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4086; the method 0.3498 (-14.4% against this run); top-k + trained correction 0.4063. M2 at 128 a layer on Qwen3-1.7B, seed 42; our reading of the rank-1 form.
