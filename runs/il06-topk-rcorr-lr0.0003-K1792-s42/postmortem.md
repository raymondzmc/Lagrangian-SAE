# Postmortem: il06-topk-rcorr-lr0.0003-K1792-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact. No non-finite value.
- (o) Final slope -3.79% over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its change at step 2,250 [digest e].

## 3. Comparison

- (o) **0.4679 at exactly K: 7.7% above the reference; still improving fast and the re-mixing matrix has moved 2.4 times as far (44.7 against 18.3): too high a rate, saved late by the decay** [digest d].

## 4. Predictions

- Worse than 1e-4: **confirmed**.
- Best of the three, so the grid is extended: **does not apply** (1e-4 is best, inside the grid).

## 5. Where the gap comes from

- (o) Worse than the reference at every position and after both kinds of token [logq, step 5000].

## 6. Surprises

- (o) The two outer rates end within 0.4% of each other from opposite sides: the grid brackets the optimum for 5,000 updates of 8 contexts.

## 7. Verdict

- **reference.** Test KL 0.4671. B3 at 8 contexts an update: 1e-4 is the rate.

