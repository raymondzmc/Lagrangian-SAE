# Postmortem: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s1

Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form), seed 1, 32 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.67% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.551 against train_kl_window_mean 0.549 over the last 10% of steps (+0.2%)
- (o) Probe KL 3.9863 before the first update and 0.5422 at the last; training KL -2.4% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 600: spike: one training batch at 2.02 nats against a mean of 0.813 before it
- (o) step 1450: spike: one training batch at 1.47 nats against a mean of 0.710 before it
- (o) step 1500: spike: one training batch at 1.59 nats against a mean of 0.766 before it
- (o) step 2300: output_share_from_bypass at 90% of its final value
- (o) step 2500: re-mixing matrix at 90% of its final change
- (o) step 2600: bypass matrix at 90% of its final norm

## 3. Comparison

- (o) **Validation KL at exactly K 0.5467**; top-k + trained correction of this count and seed 0.5523 (-1.0%); the method 0.4549 (+20.2%).

## 4. Predictions

- Within 2% of top-k + trained correction at this count and seed: **confirmed** (validation KL at exactly K 0.5467 against 0.5523, -1.0%).
- The rank-1 output vectors stay small beside the offset: **refuted** (mean norm of q over layers and signs 0.159, of the offset 0.034).
- The method stays lower: **confirmed** (0.4549 against 0.5467, -16.8%).

## 5. Where the gap comes from

- (o) q has mean norm 0.159 over layers and signs (largest 0.520) and p grew to 1.16 times its starting size (mean size 0.0104), while the re-mixing matrix moved 3.55 from the identity and the bypass has norm 3.40 (`rank1-norms.json`, read from the checkpoint on the machine).
- (i) With 32 kept neurons a layer the sum of p is of order 0.07, so the term writes a vector of norm of order 0.011 (the offset vector's norm: 0.034). A term that reads only which neurons are kept, through one direction a sign, has little to add beside a full matrix on the layer's output and a full bypass from its input.

## 6. Surprises

- (o) The term did not lower the KL: validation KL at exactly K is -1.0% against the tuned arm of the same seed and data order. A rerun of that arm reproduces its test KL to four decimals (the `-ck-` repeats), so the difference is the term's and its random start's, not rerun noise.
- (o) q is not small beside the offset vector (0.159 against 0.034).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5429; the method 0.4521 (-16.7% against this run); top-k + trained correction 0.5483. M2 at 32 a layer, seed 1; our reading of the rank-1 form.
