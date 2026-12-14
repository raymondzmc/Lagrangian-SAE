# Postmortem: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K3584-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), seed 0, 128 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.76% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.329 against train_kl_window_mean 0.339 over the last 10% of steps (-3.1%)
- (o) Probe KL 1.7957 before the first update and 0.3232 at the last; training KL -3.6% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1800: output_share_from_bypass at 90% of its final value
- (o) step 1800: spike: one training batch at 1.35 nats against a mean of 0.464 before it
- (o) step 1850: spike: one training batch at 1.62 nats against a mean of 0.478 before it
- (o) step 2000: re-mixing matrix at 90% of its final change
- (o) step 2000: bypass matrix at 90% of its final norm
- (o) step 2650: spike: one training batch at 1.20 nats against a mean of 0.408 before it

## 3. Comparison

- (o) **Validation KL at exactly K 0.3389**; top-k + trained correction of this count and seed 0.3379 (+0.3%); the method 0.2910 (+16.5%).

## 4. Predictions

- Within 2% of top-k + trained correction at this count and seed: **confirmed** (validation KL at exactly K 0.3389 against 0.3379, +0.3%).
- The rank-1 output vectors stay small beside the offset: **refuted** (mean norm of q over layers and signs 0.118, of the offset 0.041).
- The method stays lower: **confirmed** (0.2910 against 0.3389, -14.1%).

## 5. Where the gap comes from

- (o) q has mean norm 0.118 over layers and signs (largest 0.233) and p grew to 1.09 times its starting size (mean size 0.0099), while the re-mixing matrix moved 3.44 from the identity and the bypass has norm 3.29 (`rank1-norms.json`, read from the checkpoint on the machine).
- (i) With 128 kept neurons a layer the sum of p is of order 0.13, so the term writes a vector of norm of order 0.015 (the offset vector's norm: 0.041). A term that reads only which neurons are kept, through one direction a sign, has little to add beside a full matrix on the layer's output and a full bypass from its input.

## 6. Surprises

- (o) The term did not lower the KL: validation KL at exactly K is +0.3% against the tuned arm of the same seed and data order. A rerun of that arm reproduces its test KL to four decimals (the `-ck-` repeats), so the difference is the term's and its random start's, not rerun noise.
- (o) q is not small beside the offset vector (0.118 against 0.041).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3363; the method 0.2899 (-13.8% against this run); top-k + trained correction 0.3359. M2 at 128 a layer, seed 0; our reading of the rank-1 form.
