# Postmortem: il06-joint-K868-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 1.3% under K (857.1), never within 1% of K [digest c, e]. No non-finite value; 5 spike windows.
- (o) **Under-trained:** validation_kl falls by 1.27% over the last 10% of steps [digest c].
- (o) Validation 1.1% below training.

## 2. Timeline

- (o) Thresholds at 90% at step 1900, bypass share 2200, re-mixing matrix 2600, bypass matrix 2700 [digest e]. As at 5%, the thresholds finish first and are not starved: they move 0.94 of their starting size against 1.33 for the mask alone [review table].

## 3. Comparison

- (o) 0.473 at exactly K against the baseline's 0.557: **15.2% lower** on this seed, at the rule's line [digest d].
- (o) Ahead of the baseline at every point of the trajectory after step 1000: 0.636 against 0.732 at step 1450, 0.547 against 0.636 at 2700, 0.468 against 0.547 at 5000 [probe validation_kl of both runs]. Unlike at 5%, the lead does not close.

## 4. Predictions

- A, thresholds under half the mask-alone run's movement: **refuted** (0.94 against 1.33).
- A, overlap with the reference mask under 0.5: observed (0.171), and lower than at 5%.
- D: **refuted** (scale 0.995).
- B, bypass share as high as the baseline's: **confirmed** (0.184 against 0.181, mean over layers).
- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.473 against 0.471).

## 5. Where the gap comes from

- (o) By layer: counts 13 to 82 against a uniform 31 [per-layer active_count, step 5000].

## 6. Surprises

- (o) The share inside own-count top-k is 0.641 here against 0.539 for the mask alone: again nearer to magnitude ranking with the correction than without [review table].
- (o) The count's spread over tokens is 308 around 868, a third of K.

## 7. Verdict

- **reference.** Test KL 0.4719, as on 26 Nov: 15.2% below the baseline on this seed (three seeds on 26 Nov: 14.1%, neither). The arm under diagnosis, not a new method. Next: round 2 starts the selection at magnitude ranking.
