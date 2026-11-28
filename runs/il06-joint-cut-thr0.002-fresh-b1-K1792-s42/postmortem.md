# Postmortem: il06-joint-cut-thr0.002-fresh-b1-K1792-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) **The count ends 6.6% under K** (1,674) with the multiplier at 0; the scale that brings it to exactly K is 0.960 [digest c, review table]. At rate 0.005 the count ends 0.9% under K.
- (o) No non-finite value; 6 spike windows.
- (o) **Under-trained:** validation_kl falls by 5.2% over the last 20% of tokens.
- (o) Validation 2.9% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 650; re-mixing matrix at 2,200 [review table].

## 3. Comparison

- (o) **0.3755 at exactly K: 12.8% below the baseline, 1.4% below the old joint arm (not distinguishable from it), and 4.9% above the same arm at rate 0.005.**
- (o) On the probe batch at its own count it is level with the rate-0.005 run until step 1,450 (0.500 against 0.487) and behind after (0.366 against 0.345 at the end), while its count falls away from K.
- References at seed 42, 40,000 fresh contexts: baseline `il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42` 0.4304 (final slope -3.7% over the last 20% of tokens), old joint arm `il06-joint-fresh-b1-lr0.0001-K1792-s42` 0.3807 (-4.9%). Noise line for one seed: 4.3%.

## 4. Predictions

- At step 0 a magnitude cut-off: **confirmed** (same start as the 0.005 run).
- F holds at 64: **not at this rate** (1.4% below the old joint arm).
- The lower rate at least as good: **refuted**.

## 5. Where the gap comes from

- (o) By layer: 31 to 132 a layer. By token: 0.347 after frequent tokens, 0.383 after rare [logq, step 5000].

## 6. Surprises

- (o) **At this rate the thresholds are too slow for the multiplier.** The penalty pushes the count under K early; once it is under K the penalty is zero (the term only bounds the count from above) and the thresholds, at rate 0.002, do not come back down in the steps left. The run is then trained 6.6% short of its budget and scored at exactly K by a scale it was not trained at. This is a failure of the count's control, not of the selection (i). A two-sided term on the count, or a floor on the rate, would remove it; the rate-0.005 run does not show it.

## 7. Verdict

- **discard.** Test KL 0.3735: 12.8% below the baseline, 0.9% below the old joint arm (not distinguishable), 4.6% above the rate-0.005 run. Final slopes -5.2% (this run) and -3.7% (baseline). Discarded as a setting: at this rate the count falls 6.6% under K and the multiplier cannot bring it back. Next: the rate 0.01, to see on which side of 0.005 the best rate lies.
