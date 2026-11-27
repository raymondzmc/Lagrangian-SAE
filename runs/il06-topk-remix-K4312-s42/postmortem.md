# Postmortem: il06-topk-remix-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact. No non-finite value, no spike window.
- (o) **Under-trained, mildly:** validation_kl falls by 1.01% over the last 10% of steps [digest c].
- (o) Validation 3.7% below training.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2350; update-to-weight ratio under 1e-4 from step 4300 [digest e].

## 3. Comparison

- (o) 0.334 at exactly K against 0.309 with the bypass: **the bypass is worth 8%** at 5% [digest d].
- (o) Without the bypass training is faster early and ends worse: probe KL 0.386 against 0.435 at step 1450, 0.349 against 0.375 at 2700, 0.321 against 0.294 at 5000 [probe validation_kl of both runs].

## 4. Predictions

- Validation KL above the baseline's: **confirmed**, by 8%, far less than the gap on Qwen2.5-0.5B.
- Bypass share 0 and a larger re-mixing change: **confirmed** (20.6 against 17.6).
- Top-8 direction share above 0.5: **refuted** (0.121). The re-mixing is high-rank here too.

## 5. Where the gap comes from

- (o) By layer: read alone, layers are better without the bypass (single-layer KLs sum to 0.76 against 0.90; FVU 0.30 against 0.36) [per-layer reads, step 5000]. The bypass makes layers depend on each other (i).

## 6. Surprises

- (o) No spike window in either run without the bypass, against 10 and 12 with it: the bypass is where the training spikes come from (i).

## 7. Verdict

- **discard.** Test KL 0.3334, 8.6% above the baseline with the bypass. A diagnostic: the bypass is worth under a tenth at 5%, so B cannot explain the vanished gain. The bypass stays in both arms.
