# Postmortem: il06-scaled-warm-lr0.01-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact. No non-finite value. Not improving at the end by the rule (-0.31%).
- (o) Validation level with training (-0.2%).

## 2. Timeline

- (o) Same shape as its baseline: 0.294 at step 0, 0.383 at step 220, 0.405 at 1,450, 0.320 at 5,000 [probe validation_kl].

## 3. Comparison

- (o) **0.327 at exactly K against 0.315 for the warm-started baseline: 4.0% higher** [digest d].

## 4. Predictions

- At step 0 identical to the warm-started baseline: **confirmed** (0.294).
- F true, at least 5% below it: **refuted** (4.0% above).
- F false, within 2%: **refuted** as well: the scales hurt here as from a cold start.

## 5. Where the gap comes from

- (o) Worse than its baseline after rare tokens (0.356 against 0.335) and on positions 64 to 127 (0.350 against 0.297) [logq, step 5000].

## 6. Surprises

- (o) Lead a's promise, not worse at step 0, holds at step 0 only: the restart of the rate destroys the start for both arms.
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **discard.** Test KL 0.3241, 4.0% above the warm-started baseline (0.3116). Discarded; and the warm start itself is not a fair test under this schedule (see `il06-topk-rcorr-warm-K4312-s42`).
