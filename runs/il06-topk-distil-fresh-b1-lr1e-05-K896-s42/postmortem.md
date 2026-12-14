# Postmortem: il06-topk-distil-fresh-b1-lr1e-05-K896-s42

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), seed 42, 32 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -2.87% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.578 against train_kl_window_mean 0.579 over the last 10% of steps (-0.2%)
- (o) Probe KL 8.2543 before the first update and 0.5668 at the last; training KL -0.9% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 5000: best validation_kl on the probe batch: 0.567 nats
- (o) step 5000: kept set never stops changing (final rate 0.332 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.5779**; top-k + trained correction of this count and seed 0.5481 (+5.4%); the method 0.4585 (+26.0%).

## 4. Predictions

- Starts as top-k alone with zero fill, far above top-k alone with mean fill: **confirmed** (probe KL before the first update 8.254 nats).
- Ends above top-k + trained correction and above the method: **confirmed** (0.5779 against 0.5481 and 0.4585: +5.4% and +26.0%).
- Still improving at the last step: **confirmed** (training KL -0.9% over the last tenth).

## 5. Where the gap comes from

- (o) Its curve tracks the tuned arm's on the probe batch: 1.634 at step 100 and 0.5668 at the last step, against 1.056 and 0.5293 for top-k + trained correction of this count and seed (both runs' `metrics.parquet`).
- (o) It trains 751,984,000 numbers against the correction's 58,748,928, with no bypass and no offset (digest d and g); 100% of its updates had their gradient clipped (norm above 1; the largest was 2438).
- (i) Thirteen times the trained numbers end where the linear correction ends under the same top-k rule: what both leave fixed is which neurons are kept, and that is where the method's lead comes from.

## 6. Surprises

- (o) Ends +5.4% from top-k + trained correction, far below my guess of 0.75 at 64 a layer: the first hundred updates alone take the probe KL from 8.25 to 1.63, with the rate still in warm-up.
- (o) No spike window in the digest (section c); the correction arms have several.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5762; the method 0.4544 (-21.1% against this run); top-k + trained correction 0.5413. M1 at 32 a layer, seed 42; weights trained.
