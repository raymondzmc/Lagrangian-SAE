# Postmortem: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-8B, seed 42, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 18335 against K 4608, +297.9%)
- (o) NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.41% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.471 against train_kl_window_mean 0.521 over the last 10% of steps (-9.6%)
- (o) Probe KL 6.9967 before the first update and 0.4593 at the last; training KL -1.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 1300: output_share_from_bypass at 90% of its final value
- (o) step 1550: spike: one training batch at 2.23 nats against a mean of 0.704 before it
- (o) step 1750: spike: one training batch at 1.98 nats against a mean of 0.754 before it
- (o) step 2000: re-mixing matrix at 90% of its final change
- (o) step 2000: bypass matrix at 90% of its final norm
- (o) step 2500: spike: one training batch at 1.81 nats against a mean of 0.654 before it
- (o) step 5000: best validation_kl on the probe batch: 0.459 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.7748**; top-k + trained correction of this count and seed 0.5944 (+30.4%); the method 0.5419 (+43.0%).
- (o) As fitted the mask keeps 502.4 a layer (127.0 to 2946.8 by layer); the factors that bring each layer to 128 run from 1.000 to 5.017; the one common factor is 1.879.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (0.7748 against 0.5944 and 0.5419: +30.4% and +43.0%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.167 at the last step (digest f).
- (o) The count is 503.0 a layer at the last step against 128 (+293.0% over): probe KL 0.4593 at its own count and 0.9957 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +30.4% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 7.00 before training and 0.89 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.7761; the method 0.5390 (-30.5% against this run); top-k + trained correction 0.5958. With the total at K by one common factor: 1.0250. M3 (C) at 128 a layer on Qwen3-8B, seed 42; + trained correction (our pairing).
