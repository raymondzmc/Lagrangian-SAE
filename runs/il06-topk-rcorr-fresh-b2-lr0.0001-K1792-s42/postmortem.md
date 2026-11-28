# Postmortem: il06-topk-rcorr-fresh-b2-lr0.0001-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count exact. No non-finite value; 6 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -3.7% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 0.2% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 4500 of 10000 [digest e].

## 3. Comparison

- (o) **0.3978 at exactly K** after 80,000 contexts at rate 0.0001. The three rates at this budget: 0.4159 at 3e-05, 0.3978 at 0.0001, 0.4409 at 0.0003; the best is 0.0001.
- (o) Against the same rate at half the tokens (0.4304): -7.6%.

## 4. Predictions

- Lower than the same rate at 1 times the tokens: **confirmed** (-7.6%).
- Validation above training by no more than 2%: **confirmed** (-0.2%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-3.7%).
- The best rate moves down as the budget grows: the best rate at this budget is 0.0001.

## 5. Where the gap comes from

- (o) By position: 0.522 on positions 1 to 15, 0.354, 0.419 and 0.383 after. By token: 0.343 after frequent tokens, 0.442 after rare [logq, final step].

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 27.3 from the identity; it keeps growing with the budget (18.4, 27.3, 39.1 at 1, 2 and 4 times).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3945. A point of the baseline's curve; under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

