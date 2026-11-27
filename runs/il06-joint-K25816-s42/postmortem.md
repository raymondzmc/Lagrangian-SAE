# Postmortem: il06-joint-K25816-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.6% under K (25655), within 1% from step 110. No non-finite value; 5 spike windows.
- (o) **Under-trained:** validation_kl falls by 1.66% over the last 10% of steps [digest c].
- (o) Validation 2.2% below training.

## 2. Timeline

- (o) Re-mixing matrix at 90% at step 2100, thresholds at 2200, bypass matrix at 2250: all three together [digest e].

## 3. Comparison

- (o) 0.0632 at exactly K: **27.8% below the baseline** and 20.2% below the mask alone [digest d].
- (o) Ahead of the baseline from the first third of training: 0.0807 against 0.105 at step 1450, 0.0713 against 0.0960 at 2700 [probe validation_kl of both runs].

## 4. Predictions

- A, thresholds under half the mask-alone run's movement: **refuted** (0.464 against 0.494).
- A, overlap with the reference mask under 0.5: **refuted** (0.687): at 30% the joint run finds nearly the mask-alone run's selection.
- D: **refuted** (scale 0.995).
- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.0632 against 0.0626).

## 5. Where the gap comes from

- (o) By layer: counts 415 to 1340 against a uniform 922 [per-layer active_count, step 5000].

## 6. Surprises

- (o) Share inside own-count top-k 0.897: the selection is close to magnitude ranking under a learned split across layers and a count that varies by token (spread 2480). Whether the split alone gives the 28% is not measured here; top-k under this run's split at 30% would tell (i).

## 7. Verdict

- **reference.** Test KL 0.0636, as on 26 Nov: 27.0% below the baseline on this seed. Next: top-k under this run's split of K across layers at 30%, to see how much of the lead is the split.
