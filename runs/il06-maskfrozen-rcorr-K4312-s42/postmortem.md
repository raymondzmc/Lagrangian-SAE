# Postmortem: il06-maskfrozen-rcorr-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) **The count is not K during training:** the fixed thresholds keep 4230 neurons a token at step 0, 5800 by step 800 and 5433 at the end, 26% over K [digest c, f]. The thresholds do not move; the activations of later layers grow as the corrections before them train, and more of them clear the same thresholds (i).
- (o) No non-finite value; 14 of 139 spike windows [digest c].
- (o) Not improving at the end by the rule (-0.85% over the last 10% of steps) [digest c].
- (o) Validation 1.2% below training.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2000, bypass matrix at 2050, as in the baseline (2150, 2250) [digest e].
- (o) Best probe KL at step 4600 [digest e].

## 3. Comparison

- (o) **0.314 at exactly K against the baseline's 0.309: 1.4% higher** [digest d]. Against the joint arm's 0.297: 5.6% higher.
- (o) At the count it trained at (5433), its probe KL is 0.285, 3.0% under the baseline's 0.294 with 26% more neurons; brought to exactly K by a scale of 1.18 on the thresholds it is 0.315 [digest d, h]. The correction was fitted at one count and is scored at another, which the baseline is not.
- (o) Its trajectory at its own count follows the baseline's: 0.413 against 0.435 at step 1450, 0.361 against 0.375 at 2700, 0.285 against 0.294 at 5000 [digest f of both].

## 4. Predictions

- A true, at least 15% below the baseline and below the joint run: **refuted** (1.4% above the baseline).
- A false, within 5% of the baseline or above it: **confirmed**.
- F (round log, written before this result), worse than the baseline, not better: **not better is confirmed; worse is within what one seed shows** (1.4%), and the comparison is not clean because of the count.
- Bypass share below the baseline's: **refuted** (0.0615 both).
- active_count within 1% of K: **refuted** (26% over), which the hypothesis did not foresee.

## 5. Where the gap comes from

- (o) The gap to the baseline at exactly K comes with the scale of 1.18: at its own count there is none. So the measured difference is at most what dropping a fifth of its kept neurons costs a correction not trained for it (i).

## 6. Surprises

- (o) **A fixed threshold mask does not hold its count once a correction is trained under it.** Any arm with fixed thresholds and a trained correction needs the multiplier, or a rule that fixes the count, to be comparable.
- (o) Three very different selections (uniform top-k, the mask-alone thresholds, the joint thresholds) under the same correction follow nearly the same curve over training and end within 6% of each other. What they share, the correction and its 5,000 noisy steps, sets the level; the selection moves it by a few percent (i).

## 7. Verdict

- **discard.** Test KL at exactly K 0.3130, 2.0% above the baseline (0.3070); at its own count of 5444 neurons a token it is 0.2869. The mask-alone selection is not a better base for the correction than uniform top-k, so the joint arm's small lead is not thresholds that failed to reach the mask-alone solution. The run is not a clean test of F because its count left K. Next: round 2 starts the selection at magnitude ranking with the count held.
