# Postmortem: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-8B, seed 42, 64 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 12332 against K 2304, +435.3%)
- (o) NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by -0.80% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.570 against train_kl_window_mean 0.645 over the last 10% of steps (-11.6%)
- (o) Probe KL 7.1985 before the first update and 0.5680 at the last; training KL -1.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 750: spike: one training batch at 2.67 nats against a mean of 0.938 before it
- (o) step 1400: output_share_from_bypass at 90% of its final value
- (o) step 1700: spike: one training batch at 2.17 nats against a mean of 0.886 before it
- (o) step 1750: spike: one training batch at 2.40 nats against a mean of 0.927 before it
- (o) step 2050: re-mixing matrix at 90% of its final change
- (o) step 2100: bypass matrix at 90% of its final norm
- (o) step 4250: best validation_kl on the probe batch: 0.554 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.9586**; top-k + trained correction of this count and seed 0.7255 (+32.1%); the method 0.6464 (+48.3%).
- (o) As fitted the mask keeps 324.7 a layer (63.7 to 2463.9 by layer); the factors that bring each layer to 64 run from 0.977 to 4.704; the one common factor is 2.038.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (0.9586 against 0.7255 and 0.6464: +32.1% and +48.3%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.124 at the last step (digest f).
- (o) The count is 325.3 a layer at the last step against 64 (+408.3% over): probe KL 0.5680 at its own count and 1.6195 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +32.1% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 7.20 before training and 1.23 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.9573; the method 0.6456 (-32.6% against this run); top-k + trained correction 0.7245. With the total at K by one common factor: 1.4665. M3 (C) at 64 a layer on Qwen3-8B, seed 42; + trained correction (our pairing).
