# Postmortem: il06-topk-distil-fresh-b1-lr1e-05-K3584-s42

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), seed 42, 128 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -3.83% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.331 against train_kl_window_mean 0.334 over the last 10% of steps (-0.7%)
- (o) Probe KL 2.9725 before the first update and 0.3303 at the last; training KL -0.9% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1400: spike: one training batch at 0.853 nats against a mean of 0.415 before it
- (o) step 3050: spike: one training batch at 1.54 nats against a mean of 0.361 before it
- (o) step 4950: best validation_kl on the probe batch: 0.322 nats
- (o) step 5000: kept set never stops changing (final rate 0.309 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.3347**; top-k + trained correction of this count and seed 0.3339 (+0.2%); the method 0.2837 (+18.0%).

## 4. Predictions

- Starts as top-k alone with zero fill, far above top-k alone with mean fill: **confirmed** (probe KL before the first update 2.973 nats).
- Ends above top-k + trained correction and above the method: **confirmed** (0.3347 against 0.3339 and 0.2837: +0.2% and +18.0%).
- Still improving at the last step: **confirmed** (training KL -0.9% over the last tenth).

## 5. Where the gap comes from

- (o) Its curve tracks the tuned arm's on the probe batch: 0.699 at step 100 and 0.3303 at the last step, against 0.551 and 0.3183 for top-k + trained correction of this count and seed (both runs' `metrics.parquet`).
- (o) It trains 751,984,000 numbers against the correction's 58,748,928, with no bypass and no offset (digest d and g); 100% of its updates had their gradient clipped (norm above 1; the largest was 223).
- (i) Thirteen times the trained numbers end where the linear correction ends under the same top-k rule: what both leave fixed is which neurons are kept, and that is where the method's lead comes from.

## 6. Surprises

- (o) Ends +0.2% from top-k + trained correction, far below my guess of 0.75 at 64 a layer: the first hundred updates alone take the probe KL from 2.97 to 0.70, with the rate still in warm-up.
- (o) No spike window in the digest (section c); the correction arms have several.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3324; the method 0.2823 (-15.1% against this run); top-k + trained correction 0.3303. M1 at 128 a layer, seed 42; weights trained.
