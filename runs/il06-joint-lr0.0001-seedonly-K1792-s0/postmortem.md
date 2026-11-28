# Postmortem: il06-joint-lr0.0001-seedonly-K1792-s0

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Identical to the joint reference in every flag.

## 2. Timeline

- (o) Identical to the joint reference.

## 3. Comparison

- (o) **Validation KL 0.3793, the joint reference's to four figures.**

## 4. Predictions

- Within 2% of the joint reference, more than for the baseline: the first is **confirmed** (0.0%), the second **refuted**: the thresholds' discrete decisions amplify nothing.

## 5. Where the gap comes from

- (o) No gap.

## 6. Surprises

- (o) The joint arm is as repeatable as the baseline.

## 7. Verdict

- **reference.** Test KL 0.3786, equal to the joint reference's. B1: the seed alone contributes nothing.

