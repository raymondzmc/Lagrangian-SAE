# Postmortem: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-8B, seed 42, 256 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 30779 against K 9216, +234.0%)
- (o) NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +0.86% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.404 against train_kl_window_mean 0.440 over the last 10% of steps (-8.0%)
- (o) Probe KL 6.7641 before the first update and 0.3977 at the last; training KL -2.2% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 1300: output_share_from_bypass at 90% of its final value
- (o) step 1750: spike: one training batch at 2.19 nats against a mean of 0.645 before it
- (o) step 1850: spike: one training batch at 2.84 nats against a mean of 0.604 before it
- (o) step 1950: bypass matrix at 90% of its final norm
- (o) step 2000: re-mixing matrix at 90% of its final change
- (o) step 2100: spike: one training batch at 2.36 nats against a mean of 0.578 before it
- (o) step 5000: best validation_kl on the probe batch: 0.398 nats

## 3. Comparison

- (o) **Validation KL at exactly K 0.6535**; top-k + trained correction of this count and seed 0.4980 (+31.2%); the method 0.4542 (+43.9%).
- (o) As fitted the mask keeps 848.1 a layer (253.6 to 4360.4 by layer); the factors that bring each layer to 256 run from 1.000 to 4.882; the one common factor is 1.800.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (0.6535 against 0.4980 and 0.4542: +31.2% and +43.9%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.206 at the last step (digest f).
- (o) The count is 848.2 a layer at the last step against 256 (+231.3% over): probe KL 0.3977 at its own count and 0.8199 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +31.2% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 6.76 before training and 0.62 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.6566; the method 0.4552 (-30.7% against this run); top-k + trained correction 0.4934. With the total at K by one common factor: 0.8335. M3 (C) at 256 a layer on Qwen3-8B, seed 42; + trained correction (our pairing).
