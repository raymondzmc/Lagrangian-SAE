# Postmortem: il06-mask-thr0.01-K1792-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count within 2% of K at the end. No non-finite value, no spike window.
- (o) Final slope -0.6% over the last 10% of steps: not improving by the rule.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 2,400 [digest e].

## 3. Comparison

- (o) **1.215 at exactly K**; the other rate gives 0.989. The baseline with its correction is at 0.4345.

## 4. Predictions

- Rate 0.1 is chosen, as at 1% and 5%: **confirmed** (0.989 against 1.215).

## 5. Where the gap comes from

- (o) By layer: 45 to 141 neurons a layer against 64 [per-layer active_count].

## 6. Surprises

- (o) At rate 0.01 the thresholds move half as far and the run ends 23% worse: with no correction the mask needs the higher rate, the opposite of what the joint arm showed at 5% in round 2.

## 7. Verdict

- **reference.** Test KL 1.2131. The thresholds' rate for B4 at 64 a layer is 0.1 (not chosen here by validation KL at exactly K).

