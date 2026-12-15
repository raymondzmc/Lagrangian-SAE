# Postmortem: il17-band-rcorr-fresh-b1-lr3e-05-K7168-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-1.7B, seed 42, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 8471 against K 7168, +18.2%)
- (o) NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.10% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.335 against train_kl_window_mean 0.340 over the last 10% of steps (-1.5%)
- (o) Probe KL 5.6233 before the first update and 0.3328 at the last; training KL -0.4% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 2350: re-mixing matrix at 90% of its final change
- (o) step 2400: output_share_from_bypass at 90% of its final value
- (o) step 2650: bypass matrix at 90% of its final norm
- (o) step 2950: spike: one training batch at 0.760 nats against a mean of 0.366 before it
- (o) step 3450: spike: one training batch at 1.04 nats against a mean of 0.351 before it
- (o) step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- (o) step 4050: best validation_kl on the probe batch: 0.331 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.3631**; top-k + trained correction of this count and seed 0.2952 (+23.0%); the method 0.2582 (+40.7%).
- (o) As fitted the mask keeps 304.5 a layer (221.3 to 399.2 by layer); the factors that bring each layer to 256 run from 0.902 to 1.197; the one common factor is 1.077.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (0.3631 against 0.2952 and 0.2582: +23.0% and +40.7%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.341 at the last step (digest f).
- (o) The count is 304.4 a layer at the last step against 256 (+18.9% over): probe KL 0.3328 at its own count and 0.3648 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +23.0% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 5.62 before training and 0.65 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3645; the method 0.2593 (-28.9% against this run); top-k + trained correction 0.2958. With the total at K by one common factor: 0.3697. M3 (C) at 256 a layer on Qwen3-1.7B, seed 42; + trained correction (our pairing).
