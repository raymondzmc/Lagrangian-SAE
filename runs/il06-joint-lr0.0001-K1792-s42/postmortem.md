# Postmortem: il06-joint-lr0.0001-K1792-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count 0.6% under K (1,782). No non-finite value; 5 spike windows.
- (o) **Under-trained:** validation_kl falls by 1.54% over the last 10% of steps.
- (o) Validation 4.2% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 1,850, re-mixing matrix at 2,350 [digest e].

## 3. Comparison

- (o) **0.3793 at exactly K against the baseline's 0.4345: 12.7% lower** at matched tokens. Final slopes: -1.54% (this run), -2.92% (baseline).
- (o) Along the curve: 0.555 against 0.597 at 6,400 contexts, 0.529 against 0.590 at 11,200, 0.451 against 0.518 at 21,600, 0.362 against 0.429 at 40,000 [probe validation_kl of both]. Ahead from the first fifth of training on.

## 4. Predictions

- Reaches the count within 2%: **confirmed**.
- Between the 1% joint run's 0.473 and the 5% one's 0.297: **confirmed** (0.379).
- Still improving at the end: **confirmed**.

## 5. Where the gap comes from

- (o) By layer: 26 to 147 neurons a layer against 64. By position: 0.452 on positions 1 to 15 (baseline 0.561), 0.35 to 0.37 after (0.40 to 0.43). By token: 0.337 frequent (0.375), 0.384 rare (0.478): the gain is twice as large after rare tokens [logq, step 5000].

## 6. Surprises

- (o) At 64 a layer the old joint arm's lead is three times what it was at 154 a layer (4.0%). Share inside own-count top-k 0.723: it is no nearer magnitude ranking than at 5%.

## 7. Verdict

- **reference.** Test KL 0.3786, 12.5% below the baseline's 0.4325, nine times the data-order noise of the baseline. No verdict: both runs are under-trained and the baseline's slope is steeper; B4's curves decide.

