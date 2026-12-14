# Postmortem: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s42

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), seed 42, 256 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.21% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.242 against train_kl_window_mean 0.253 over the last 10% of steps (-4.3%)
- (o) Probe KL 0.7567 before the first update and 0.2383 at the last; training KL -1.6% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 700: spike: one training batch at 1.17 nats against a mean of 0.383 before it
- (o) step 1800: output_share_from_bypass at 90% of its final value
- (o) step 2000: re-mixing matrix at 90% of its final change
- (o) step 2050: bypass matrix at 90% of its final norm
- (o) step 2350: spike: one training batch at 1.16 nats against a mean of 0.330 before it
- (o) step 3300: spike: one training batch at 0.804 nats against a mean of 0.305 before it

## 3. Comparison

- (o) **Validation KL at exactly K 0.2546**; top-k + trained correction of this count and seed 0.2612 (-2.5%); the method 0.2271 (+12.1%).

## 4. Predictions

- Within 2% of top-k + trained correction at this count and seed: **refuted** (validation KL at exactly K 0.2546 against 0.2612, -2.5%).
- The rank-1 output vectors stay small beside the offset: **refuted** (mean norm of q over layers and signs 0.103, of the offset 0.039).
- The method stays lower: **confirmed** (0.2271 against 0.2546, -10.8%).

## 5. Where the gap comes from

- (o) q has mean norm 0.103 over layers and signs (largest 0.123) and p grew to 1.06 times its starting size (mean size 0.0096), while the re-mixing matrix moved 3.25 from the identity and the bypass has norm 3.04 (`rank1-norms.json`, read from the checkpoint on the machine).
- (i) With 256 kept neurons a layer the sum of p is of order 0.18, so the term writes a vector of norm of order 0.018 (the offset vector's norm: 0.039). A term that reads only which neurons are kept, through one direction a sign, has little to add beside a full matrix on the layer's output and a full bypass from its input.

## 6. Surprises

- (o) The term did not lower the KL: validation KL at exactly K is -2.5% against the tuned arm of the same seed and data order. A rerun of that arm reproduces its test KL to four decimals (the `-ck-` repeats), so the difference is the term's and its random start's, not rerun noise.
- (o) q is not small beside the offset vector (0.103 against 0.039).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.2514; the method 0.2236 (-11.1% against this run); top-k + trained correction 0.2565. M2 at 256 a layer, seed 42; our reading of the rank-1 form.
