# Postmortem: il06-topk-rcorr-lr0.0001-K896-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact. No non-finite value.
- (o) Final slope -0.64%: not improving by the rule.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its change at step 2,500 [digest e].

## 3. Comparison

- (o) **0.549 at exactly K (32 a layer). The correction with no neuron kept is at 1.56: 2.8 times higher.**

## 4. Predictions

- Far below 1.56: **confirmed**.
- The smallest gap at 32 a layer, near the 1% baseline's 0.557: **confirmed** (0.549).

## 5. Where the gap comes from

- (o) By position: 0.703 on positions 1 to 15, 0.52 to 0.57 after.

## 6. Surprises

- (o) The bypass carries 0.15 to 0.18 of a layer's output at every count from 32 to 256.

## 7. Verdict

- **reference.** Test KL 0.5483. B6: at 32 a layer the kept neurons carry the result; the bypass lead stays closed.

