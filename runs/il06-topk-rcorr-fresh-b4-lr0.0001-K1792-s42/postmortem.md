# Postmortem: il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count exact. No non-finite value; 13 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -5.7% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 0.9% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 8650 of 20000 [digest e].

## 3. Comparison

- (o) **0.3510 at exactly K** after 160,000 contexts at rate 0.0001. The three rates at this budget: 0.3608 at 3e-05, 0.3510 at 0.0001, 0.4139 at 0.0003; the best is 0.0001.
- (o) Against the same rate at half the tokens (0.3978): -11.8%.

## 4. Predictions

- Lower than the same rate at 2 times the tokens: **confirmed** (-11.8%).
- Validation above training by no more than 2%: **confirmed** (-0.9%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-5.7%).
- The best rate moves down as the budget grows: the best rate at this budget is 0.0001; at 4 times the tokens 3e-5 is +2.8% from 1e-4, so the gap between the two has closed from +8.7% at 1 times but the order has not turned.

## 5. Where the gap comes from

- (o) By position: 0.459 on positions 1 to 15, 0.309, 0.356 and 0.336 after. By token: 0.301 after frequent tokens, 0.381 after rare [logq, final step].

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 39.1 from the identity; it keeps growing with the budget (18.4, 27.3, 39.1 at 1, 2 and 4 times).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3491. A point of the baseline's curve; under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

