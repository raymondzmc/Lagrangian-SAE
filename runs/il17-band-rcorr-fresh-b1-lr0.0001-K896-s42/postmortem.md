# Postmortem: il17-band-rcorr-fresh-b1-lr0.0001-K896-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-1.7B, seed 42, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 1795 against K 896.0, +100.3%)
- (o) NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +0.80% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.654 against train_kl_window_mean 0.700 over the last 10% of steps (-6.5%)
- (o) Probe KL 7.1120 before the first update and 0.6518 at the last; training KL -0.9% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 1400: spike: one training batch at 3.18 nats against a mean of 1.01 before it
- (o) step 1550: spike: one training batch at 2.50 nats against a mean of 0.900 before it
- (o) step 2150: spike: one training batch at 3.15 nats against a mean of 0.840 before it
- (o) step 2400: re-mixing matrix at 90% of its final change
- (o) step 2500: output_share_from_bypass at 90% of its final value
- (o) step 2750: bypass matrix at 90% of its final norm
- (o) step 4800: best validation_kl on the probe batch: 0.644 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.8726**; top-k + trained correction of this count and seed 0.7120 (+22.6%); the method 0.6305 (+38.4%).
- (o) As fitted the mask keeps 64.4 a layer (17.3 to 113.6 by layer); the factors that bring each layer to 32 run from 0.704 to 1.630; the one common factor is 1.295.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (0.8726 against 0.7120 and 0.6305: +22.6% and +38.4%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.244 at the last step (digest f).
- (o) The count is 64.3 a layer at the last step against 32 (+100.9% over): probe KL 0.6518 at its own count and 0.8885 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +22.6% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 7.11 before training and 4.14 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.8647; the method 0.6288 (-27.3% against this run); top-k + trained correction 0.7084. With the total at K by one common factor: 0.9076. M3 (C) at 32 a layer on Qwen3-1.7B, seed 42; + trained correction (our pairing).
