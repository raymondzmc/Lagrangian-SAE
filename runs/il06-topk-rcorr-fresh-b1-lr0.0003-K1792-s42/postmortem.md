# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0003-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count exact. No non-finite value; 3 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -8.3% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 2.1% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2250 of 5000 [digest e].

## 3. Comparison

- (o) **0.4811 at exactly K** after 40,000 contexts at rate 0.0003. The three rates at this budget: 0.4680 at 3e-05, 0.4304 at 0.0001, 0.4811 at 0.0003; the best is 0.0001.

## 4. Predictions

- Within 2% of the same run on the old 40,000 contexts (0.4679): **refuted** (+2.8%).
- Validation above training by no more than 2%: **confirmed** (-2.1%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-8.3%).
- The best rate moves down as the budget grows: the best rate at this budget is 0.0001.

## 5. Where the gap comes from

- (o) By position: 0.649 on positions 1 to 15, 0.407, 0.471 and 0.452 after. By token: 0.401 after frequent tokens, 0.514 after rare [logq, final step].

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 45.6 from the identity; it keeps growing with the budget (45.6, 68.2, 105 at 1, 2 and 4 times).
- (o) The highest rate is the worst at every budget and still falls fastest at the end: it is held back until the schedule decays.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4782. A point of the baseline's curve; under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

