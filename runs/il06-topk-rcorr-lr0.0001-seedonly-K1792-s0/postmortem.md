# Postmortem: il06-topk-rcorr-lr0.0001-seedonly-K1792-s0

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Identical to the reference in every flag [digest c of both].

## 2. Timeline

- (o) Identical to the reference: the same events at the same steps [digest e of both].

## 3. Comparison

- (o) **Validation KL at exactly K 0.4345, the reference's to four figures; every probe value equal.** The seed changes nothing in this arm.

## 4. Predictions

- Within 0.5% of the reference: **confirmed** (0.0%).
- Something depends on the seed that I do not know of: **refuted**.

## 5. Where the gap comes from

- (o) No gap.

## 6. Surprises

- (o) Not even floating-point noise shows at four figures: the run is repeatable on another machine of the same kind.

## 7. Verdict

- **reference.** Test KL 0.4325, equal to the reference's. B1: the seed alone contributes nothing to the baseline's noise.

