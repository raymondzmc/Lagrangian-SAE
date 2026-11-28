# Postmortem: il06-scaled-jointalloc-lr0.01-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact (4312). No non-finite value. **Under-trained:** -2.57% over the last 10% of steps.

## 2. Timeline

- (o) Scales still moving at step 3,550; the correction settles at 2,000 [digest e].

## 3. Comparison

- (o) **0.324 at exactly K against its parent's 0.302** (top-k under the same split, no scales): 7.3% higher; 4.8% above the uniform baseline [digest d].

## 4. Predictions

- At step 0 it is its parent: **confirmed**.
- F true, below its parent: **refuted** (7.3% above).
- F false, within 2%: **refuted** as well: the scales hurt.

## 5. Where the gap comes from

- (o) Worse than the baseline on positions 1 to 15 (0.475 against 0.422) and after rare tokens (0.346 against 0.325) [logq, step 5000].

## 6. Surprises

- (o) The same harm as with a uniform split (rate 0.01: +9.6%), so the harm comes from the scales, not from the split.
- (i) One seed. The provisional spread at 5% (three seeds of 26 Nov) is 1.4% of the baseline's KL, so a single-seed difference under about 4.3% is not distinguishable; B1's own measurement replaces this.

## 7. Verdict

- **discard.** Test KL 0.3234, 7.6% above top-k under the same split (0.3005). Discarded: the scales hurt under either split.
