# Postmortem: il06-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42

Amendment 2's variable-count baseline as first built: an untrained magnitude cut-off per layer calibrated once, before training, with the trained correction at 0.0003 (64 a layer, seed 42; Qwen3-0.6B, 40,000 fresh contexts). The count is K on average over tokens only at calibration and at scoring. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) **The count does not stay at K:** at the end of training the mask keeps 3521 neurons a token on the probe batch (+96.5% from K = 1792); scoring multiplies every cut-off by 1.540 to bring the mean count back to K [digest c, d].
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -6.1% over the last 20% of tokens.
- (o) Validation 2.0% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains. The count rises as the correction moves and settles once it does (logq, active_count).

## 3. Comparison

- (o) **0.4616 at K on average; +7.3% against top-k with the correction at its chosen rate (0.4304)**, -4.1% against top-k at this rate (0.4811), at matched tokens.
- (o) At the count it trained at (3521 a token) the probe batch gives 0.356 nats: the run is scored far from where its correction was fitted.
- (o) The grid at this count: 0.0003: 0.4616, 3e-05: 0.4218.

## 4. Predictions

- The scale for exactly K stays within 2% of 1: **refuted** (1.540).
- Below top-k with the correction: **refuted** (+7.3%).
- Still improving at the end: **confirmed**.

## 5. Where the gap comes from

- (i) From the mismatch of counts: the correction is fitted to a mask that keeps 1.96 times K, and is scored with every cut-off raised by 54%.

## 6. Surprises

- (o) The drift itself: an untrained cut-off calibrated before training keeps 1.96 times K after it. The kept form's multiplier holds the count within 0.5% of K.

## 7. Verdict

- **reference.** Test KL 0.4609 at K on average (+7.6% against top-k with the correction, 0.4282); slopes -6.1% (this run) and -3.7% (top-k), both under-trained. Not the baseline the method is judged against: its count drifted, which handicaps it. Replaced by the same arm with its cut-off kept calibrated (`cutoff-track-rcorr`); both are reported.
