# Postmortem: il06-joint-lr0.0001-order0-K1792-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count 1.7% under K (1,762). No non-finite value; 3 spike windows.
- (o) **Under-trained:** -1.25% over the last 10% of steps.
- (o) Validation 1.1% above training (the only wave 1 run with that sign; one pass, so not memory).

## 2. Timeline

- (o) Thresholds at 90% at step 1,800, re-mixing matrix at 2,300 [digest e].

## 3. Comparison

- (o) **0.3782 at exactly K against the joint reference's 0.3793: 0.3% lower.** On the probe batch it ends 8% higher (0.391 against 0.362): the probe batch alone would have misled.

## 4. Predictions

- Within 5% of the joint reference: **confirmed** (0.3%).

## 5. Where the gap comes from

- (o) By layer: the same split (26 to 150 a layer).

## 6. Surprises

- (o) The 8-context probe batch differs by 8% between two runs whose 592-context validation differs by 0.3%. End-of-run comparisons must use the validation number; the probe is for the shape of a curve (i).

## 7. Verdict

- **reference.** Test KL 0.3796, 0.3% above the joint reference's 0.3786. B1: the data order moves the joint arm by 0.3% in either direction.

