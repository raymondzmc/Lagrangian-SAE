# Postmortem: il06-joint-remix-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 1.8% under K (4235), never within 1% [digest c, e]. No non-finite value, no spike window.
- (o) **Under-trained:** validation_kl falls by 2.62% over the last 10% of steps [digest c].
- (o) Validation 3.9% below training.

## 2. Timeline

- (o) Thresholds at 90% at step 1650, re-mixing matrix at 2450 [digest e].

## 3. Comparison

- (o) 0.321 at exactly K against 0.334 for top-k without the bypass: **3.9% lower**, the same lead as with the bypass (4.0%) [digest d].
- (o) Level with its baseline through training: 0.385 against 0.386 at step 1450, 0.353 against 0.349 at 2700, 0.307 against 0.321 at 5000 [probe validation_kl of both runs].

## 4. Predictions

- B true, at least 15% below top-k without the bypass: **refuted** (3.9%).
- B false, lead as small as with the bypass: **confirmed**.
- Thresholds move further and overlap with the reference mask is higher than with the bypass: the first is **refuted** (0.964 against 1.08), the second **confirmed** but small (0.317 against 0.278).

## 5. Where the gap comes from

- (o) By layer: counts 86 to 272, the same split as with the bypass [per-layer active_count, step 5000].

## 6. Surprises

- (o) The kept set moves towards top-k here too: share inside own-count top-k 0.756 at the end [review table]. So the pull towards magnitude ranking comes from the re-mixing matrix, not from the bypass (i).

## 7. Verdict

- **discard.** Test KL 0.3208, 3.8% below top-k without the bypass. A diagnostic: the mask's lead is the same with and without the bypass. B is refuted.
