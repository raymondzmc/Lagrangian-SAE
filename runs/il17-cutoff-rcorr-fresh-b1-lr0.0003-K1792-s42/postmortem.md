# Postmortem: il17-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42

Amendment 2's variable-count baseline as first built: an untrained magnitude cut-off per layer calibrated once, before training, with the trained correction at 0.0003 (64 a layer, seed 42; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens only at calibration and at scoring. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) **The count does not stay at K:** at the end of training the mask keeps 4596 neurons a token on the probe batch (+156.5% from K = 1792); scoring multiplies every cut-off by 1.806 to bring the mean count back to K [digest c, d].
- (o) No non-finite value; 26 spike windows.
- (o) **Under-trained:** validation_kl changes by -11.3% over the last 20% of tokens.
- (o) Validation 4.6% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains. The count rises as the correction moves and settles once it does (logq, active_count).

## 3. Comparison

- (o) **0.6910 at K on average; +26.1% against top-k with the correction at its chosen rate (0.5480)**, +3.5% against top-k at this rate (0.6673), at matched tokens.
- (o) At the count it trained at (4596 a token) the probe batch gives 0.509 nats: the run is scored far from where its correction was fitted.
- (o) The grid at this count: 0.0001: 0.6032, 0.0003: 0.6910, 1e-05: 0.6493, 3e-05: 0.5792.

## 4. Predictions

- The scale for exactly K stays within 2% of 1: **refuted** (1.806).
- Below top-k with the correction: **refuted** (+26.1%).
- Still improving at the end: **confirmed**.

## 5. Where the gap comes from

- (i) From the mismatch of counts: the correction is fitted to a mask that keeps 2.56 times K, and is scored with every cut-off raised by 81%.

## 6. Surprises

- (o) The drift itself: an untrained cut-off calibrated before training keeps 2.56 times K after it. The kept form's multiplier holds the count within 0.5% of K.

## 7. Verdict

- **reference.** Test KL 0.6925 at K on average (+26.5% against top-k with the correction, 0.5475); slopes -11.3% (this run) and -7.2% (top-k), both under-trained. Not the baseline the method is judged against: its count drifted, which handicaps it. Replaced by the same arm with its cut-off kept calibrated (`cutoff-track-rcorr`); both are reported.
