# Postmortem: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s1

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), seed 1, 256 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.41% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.246 against train_kl_window_mean 0.254 over the last 10% of steps (-2.9%)
- (o) Probe KL 0.7692 before the first update and 0.2456 at the last; training KL -2.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 350: spike: one training batch at 1.51 nats against a mean of 0.395 before it
- (o) step 600: spike: one training batch at 1.69 nats against a mean of 0.469 before it
- (o) step 1100: spike: one training batch at 1.49 nats against a mean of 0.396 before it
- (o) step 1600: output_share_from_bypass at 90% of its final value
- (o) step 1900: re-mixing matrix at 90% of its final change
- (o) step 1900: bypass matrix at 90% of its final norm

## 3. Comparison

- (o) **Validation KL at exactly K 0.2532**; top-k + trained correction of this count and seed 0.2556 (-1.0%); the method 0.2275 (+11.3%).

## 4. Predictions

- Within 2% of top-k + trained correction at this count and seed: **confirmed** (validation KL at exactly K 0.2532 against 0.2556, -1.0%).
- The rank-1 output vectors stay small beside the offset: **refuted** (mean norm of q over layers and signs 0.103, of the offset 0.038).
- The method stays lower: **confirmed** (0.2275 against 0.2532, -10.2%).

## 5. Where the gap comes from

- (o) q has mean norm 0.103 over layers and signs (largest 0.121) and p grew to 1.06 times its starting size (mean size 0.0095), while the re-mixing matrix moved 3.24 from the identity and the bypass has norm 3.05 (`rank1-norms.json`, read from the checkpoint on the machine).
- (i) With 256 kept neurons a layer the sum of p is of order 0.18, so the term writes a vector of norm of order 0.018 (the offset vector's norm: 0.038). A term that reads only which neurons are kept, through one direction a sign, has little to add beside a full matrix on the layer's output and a full bypass from its input.

## 6. Surprises

- (o) The term did not lower the KL: validation KL at exactly K is -1.0% against the tuned arm of the same seed and data order. A rerun of that arm reproduces its test KL to four decimals (the `-ck-` repeats), so the difference is the term's and its random start's, not rerun noise.
- (o) q is not small beside the offset vector (0.103 against 0.038).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.2502; the method 0.2246 (-10.2% against this run); top-k + trained correction 0.2537. M2 at 256 a layer, seed 1; our reading of the rank-1 form.
