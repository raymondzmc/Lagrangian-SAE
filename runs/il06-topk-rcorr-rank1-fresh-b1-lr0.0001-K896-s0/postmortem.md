# Postmortem: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s0

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), seed 0, 32 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +0.19% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.541 against train_kl_window_mean 0.549 over the last 10% of steps (-1.5%)
- (o) Probe KL 3.9464 before the first update and 0.5401 at the last; training KL -2.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1650: spike: one training batch at 1.55 nats against a mean of 0.718 before it
- (o) step 1800: spike: one training batch at 1.41 nats against a mean of 0.694 before it
- (o) step 2250: output_share_from_bypass at 90% of its final value
- (o) step 2550: re-mixing matrix at 90% of its final change
- (o) step 2650: bypass matrix at 90% of its final norm
- (o) step 4550: best validation_kl on the probe batch: 0.539 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.5489**; top-k + trained correction of this count and seed 0.5489 (-0.0%); the method 0.4622 (+18.7%).

## 4. Predictions

- Within 2% of top-k + trained correction at this count and seed: **confirmed** (validation KL at exactly K 0.5489 against 0.5489, -0.0%).
- The rank-1 output vectors stay small beside the offset: **refuted** (mean norm of q over layers and signs 0.151, of the offset 0.036).
- The method stays lower: **confirmed** (0.4622 against 0.5489, -15.8%).

## 5. Where the gap comes from

- (o) q has mean norm 0.151 over layers and signs (largest 0.297) and p grew to 1.15 times its starting size (mean size 0.0104), while the re-mixing matrix moved 3.59 from the identity and the bypass has norm 3.47 (`rank1-norms.json`, read from the checkpoint on the machine).
- (i) With 32 kept neurons a layer the sum of p is of order 0.07, so the term writes a vector of norm of order 0.010 (the offset vector's norm: 0.036). A term that reads only which neurons are kept, through one direction a sign, has little to add beside a full matrix on the layer's output and a full bypass from its input.

## 6. Surprises

- (o) The term did not lower the KL: validation KL at exactly K is -0.0% against the tuned arm of the same seed and data order. A rerun of that arm reproduces its test KL to four decimals (the `-ck-` repeats), so the difference is the term's and its random start's, not rerun noise.
- (o) q is not small beside the offset vector (0.151 against 0.036).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5453; the method 0.4604 (-15.6% against this run); top-k + trained correction 0.5468. M2 at 32 a layer, seed 0; our reading of the rank-1 form.
