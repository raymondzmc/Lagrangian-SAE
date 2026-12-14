# Postmortem: il06-topk-distil-fresh-b1-lr1e-05-K7168-s0

Top-k with every weight trained on the KL from a frozen copy (M1, weights trained), seed 0, 256 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 7168 against K 7168, +0.0%)
- (o) NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.54% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.241 against train_kl_window_mean 0.245 over the last 10% of steps (-1.9%)
- (o) Probe KL 1.6262 before the first update and 0.2386 at the last; training KL -3.0% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 0: active_count within 1% of K from here on
- (o) step 1800: spike: one training batch at 0.580 nats against a mean of 0.284 before it
- (o) step 3400: spike: one training batch at 0.680 nats against a mean of 0.262 before it
- (o) step 4900: best validation_kl on the probe batch: 0.235 nats
- (o) step 5000: kept set never stops changing (final rate 0.286 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.2428**; top-k + trained correction of this count and seed 0.2544 (-4.6%); the method 0.2291 (+6.0%).

## 4. Predictions

- Starts far above top-k alone with mean fill: **refuted** (probe KL before the first update 1.626).
- Ends above top-k + trained correction and above the method: **refuted** (0.2428 against 0.2544 and 0.2291: -4.6% and +6.0%).
- Still improving at the last step: **confirmed** (training KL -3.0% over the last tenth).

## 5. Where the gap comes from

- (o) Its curve tracks the tuned arm's on the probe batch: 0.454 at step 100 and 0.2386 at the last step, against 0.378 and 0.2456 for top-k + trained correction of this count and seed (both runs' `metrics.parquet`).
- (o) It trains 751,984,000 numbers against the correction's 58,748,928, with no bypass and no offset (digest d and g); 100% of its updates had their gradient clipped (norm above 1; the largest was 64).
- (i) Thirteen times the trained numbers end where the linear correction ends under the same top-k rule: what both leave fixed is which neurons are kept, and that is where the method's lead comes from.

## 6. Surprises

- (o) Ends -4.6% from top-k + trained correction, far below my guess of 0.75 at 64 a layer: the first hundred updates alone take the probe KL from 1.63 to 0.45, with the rate still in warm-up.
- (o) No spike window in the digest (section c); the correction arms have several.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.2436; the method 0.2273 (-6.7% against this run); top-k + trained correction 0.2515. M1 at 256 a layer, seed 0; weights trained.
