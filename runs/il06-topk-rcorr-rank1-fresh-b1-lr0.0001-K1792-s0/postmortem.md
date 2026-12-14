# Postmortem: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), seed 0, 64 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1792 against K 1792, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.01% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.431 against train_kl_window_mean 0.432 over the last 10% of steps (-0.1%)
- (o) Probe KL 2.9360 before the first update and 0.4293 at the last; training KL -3.0% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1850: spike: one training batch at 1.16 nats against a mean of 0.554 before it
- (o) step 2200: output_share_from_bypass at 90% of its final value
- (o) step 2400: re-mixing matrix at 90% of its final change
- (o) step 2500: bypass matrix at 90% of its final norm
- (o) step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- (o) step 4800: best validation_kl on the probe batch: 0.427 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.4315**; top-k + trained correction of this count and seed 0.4337 (-0.5%); the method 0.3750 (+15.1%).

## 4. Predictions

- Within 2% of top-k + trained correction at this count and seed: **confirmed** (validation KL at exactly K 0.4315 against 0.4337, -0.5%).
- The rank-1 output vectors stay small beside the offset: **refuted** (mean norm of q over layers and signs 0.132, of the offset 0.035).
- The method stays lower: **confirmed** (0.3750 against 0.4315, -13.1%).

## 5. Where the gap comes from

- (o) q has mean norm 0.132 over layers and signs (largest 0.366) and p grew to 1.13 times its starting size (mean size 0.0102), while the re-mixing matrix moved 3.34 from the identity and the bypass has norm 3.19 (`rank1-norms.json`, read from the checkpoint on the machine).
- (i) With 64 kept neurons a layer the sum of p is of order 0.09, so the term writes a vector of norm of order 0.012 (the offset vector's norm: 0.035). A term that reads only which neurons are kept, through one direction a sign, has little to add beside a full matrix on the layer's output and a full bypass from its input.

## 6. Surprises

- (o) The term did not lower the KL: validation KL at exactly K is -0.5% against the tuned arm of the same seed and data order. A rerun of that arm reproduces its test KL to four decimals (the `-ck-` repeats), so the difference is the term's and its random start's, not rerun noise.
- (o) q is not small beside the offset vector (0.132 against 0.035).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4308; the method 0.3737 (-13.3% against this run); top-k + trained correction 0.4326. M2 at 64 a layer, seed 0; our reading of the rank-1 form.
