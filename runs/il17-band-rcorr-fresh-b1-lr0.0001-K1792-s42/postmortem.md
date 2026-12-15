# Postmortem: il17-band-rcorr-fresh-b1-lr0.0001-K1792-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-1.7B, seed 42, 64 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 3329 against K 1792, +85.7%)
- (o) NaN or spike: yes (0 non-finite values, 26 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.54% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.518 against train_kl_window_mean 0.543 over the last 10% of steps (-4.7%)
- (o) Probe KL 6.6845 before the first update and 0.5124 at the last; training KL -1.2% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 400: spike: one training batch at 3.01 nats against a mean of 0.850 before it
- (o) step 850: spike: one training batch at 3.22 nats against a mean of 0.914 before it
- (o) step 2300: re-mixing matrix at 90% of its final change
- (o) step 2300: output_share_from_bypass at 90% of its final value
- (o) step 2350: spike: one training batch at 2.21 nats against a mean of 0.636 before it
- (o) step 2550: bypass matrix at 90% of its final norm
- (o) step 4800: best validation_kl on the probe batch: 0.511 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.6792**; top-k + trained correction of this count and seed 0.5480 (+23.9%); the method 0.4727 (+43.7%).
- (o) As fitted the mask keeps 119.7 a layer (51.0 to 198.2 by layer); the factors that bring each layer to 64 run from 0.817 to 1.585; the one common factor is 1.281.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (0.6792 against 0.5480 and 0.4727: +23.9% and +43.7%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.275 at the last step (digest f).
- (o) The count is 119.6 a layer at the last step against 64 (+86.9% over): probe KL 0.5124 at its own count and 0.6952 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +23.9% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 6.68 before training and 1.31 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.6778; the method 0.4726 (-30.3% against this run); top-k + trained correction 0.5475. With the total at K by one common factor: 0.7021. M3 (C) at 64 a layer on Qwen3-1.7B, seed 42; + trained correction (our pairing).
