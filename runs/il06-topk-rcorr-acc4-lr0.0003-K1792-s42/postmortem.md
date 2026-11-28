# Postmortem: il06-topk-rcorr-acc4-lr0.0003-K1792-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact. No non-finite value, no spike window (the larger batch smooths the loss).
- (o) Final slope -0.47% over the last 10% of updates.
- (o) Validation 1% to 2% below training.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its change at update 600 to 750 of 1,250, the same share of training as at 8 contexts an update [digest e].

## 3. Comparison

- (o) **0.4489 at exactly K after the same 40,000 contexts: 3.3% above the reference, the best of the three at this level** (0.4345 at 8 contexts an update, rate 1e-4) [digest d].
- (o) At matched contexts read, rate 1e-4: 0.589 against 0.597 at 6,400 contexts and 0.451 against 0.429 at 40,000 [probe validation_kl]. The larger batch is level early and behind at the end.

## 4. Predictions

- At the same rate worse than 8 contexts an update: **confirmed** (refuted here: 0.4489 against 0.4679, better).
- Its best rate is the highest of the three: **confirmed** (3e-4), so one further rate (1e-3) is run before the level is settled.
- Best within 3% of the best at 8 contexts: **not met, narrowly** (3.3% above), which is inside the noise of one pair (1.4%, three times that is 4.3%).

## 5. Where the gap comes from

- (o) Behind the reference mostly after rare tokens (for example 0.512 against 0.478 at rate 1e-4) [logq, final step].

## 6. Surprises

- (o) Same seconds for the same tokens (2,036 to 2,191 s against 2,134 s): the larger batch is neither cheaper nor dearer.

## 7. Verdict

- **reference.** Test KL 0.4444. B3: at the same tokens and cost, 32 contexts an update is not better than 8 at any of the three rates' best; 8 contexts an update is kept, subject to the one further run at 1e-3.

