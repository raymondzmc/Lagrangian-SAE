# Postmortem: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-8B, seed 42, 32 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 7298 against K 1152, +533.5%)
- (o) NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.50% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.685 against train_kl_window_mean 0.768 over the last 10% of steps (-10.9%)
- (o) Probe KL 7.2269 before the first update and 0.6664 at the last; training KL -1.2% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 850: spike: one training batch at 3.08 nats against a mean of 1.13 before it
- (o) step 1200: output_share_from_bypass at 90% of its final value
- (o) step 2000: re-mixing matrix at 90% of its final change
- (o) step 2050: bypass matrix at 90% of its final norm
- (o) step 2100: spike: one training batch at 2.65 nats against a mean of 0.959 before it
- (o) step 2450: spike: one training batch at 2.55 nats against a mean of 0.893 before it
- (o) step 5000: best validation_kl on the probe batch: 0.666 nats

## 3. Comparison

- (o) **Validation KL at exactly K 1.1561**; top-k + trained correction of this count and seed 0.8815 (+31.2%); the method 0.7716 (+49.8%).
- (o) As fitted the mask keeps 198.2 a layer (32.1 to 1335.2 by layer); the factors that bring each layer to 32 run from 0.915 to 4.228; the one common factor is 2.076.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (1.1561 against 0.8815 and 0.7716: +31.2% and +49.8%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.104 at the last step (digest f).
- (o) The count is 198.3 a layer at the last step against 32 (+519.7% over): probe KL 0.6664 at its own count and 1.8525 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +31.2% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 7.23 before training and 2.84 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 1.1561; the method 0.7698 (-33.4% against this run); top-k + trained correction 0.8784. With the total at K by one common factor: 1.7888. M3 (C) at 32 a layer on Qwen3-8B, seed 42; + trained correction (our pairing).
