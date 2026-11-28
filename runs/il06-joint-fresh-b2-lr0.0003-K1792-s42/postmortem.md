# Postmortem: il06-joint-fresh-b2-lr0.0003-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count -1.1% from K (1772). No non-finite value; 9 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -8.0% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 3.6% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 4650 of 10000; thresholds at 90% of their movement at step 3100 [digest e].

## 3. Comparison

- (o) **0.4090 at exactly K** after 80,000 contexts at rate 0.0003. The three rates at this budget: 0.3583 at 3e-05, 0.3394 at 0.0001, 0.4090 at 0.0003; the best is 0.0001.
- (o) Against the same rate at half the tokens (0.4275): -4.3%.
- (o) **Against the baseline at the same rate and budget (0.4409): -7.2%** at matched tokens. Final slopes over the last 20% of tokens: -8.0% (this run), -8.8% (baseline).
- (o) Each arm at its best rate at this budget: joint 0.3394 (0.0001) against baseline 0.3978 (0.0001): -14.7%.

## 4. Predictions

- Lower than the same rate at 1 times the tokens: **confirmed** (-4.3%).
- Validation above training by no more than 2%: **confirmed** (-3.6%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-8.0%).
- The count ends within 1% of K: **refuted** (-1.1%).
- The lead as the budget grows, at this rate: -11.1% at 1 times, -7.2% at 2 times, -6.6% at 4 times.

## 5. Where the gap comes from

- (o) By position: 0.530 on positions 1 to 15, 0.367, 0.413 and 0.389 after. By token: 0.364 after frequent tokens, 0.431 after rare [logq, final step].
- (o) Against the baseline at this rate and budget: 0.364 against 0.391 after frequent tokens, 0.431 against 0.483 after rare ones. By layer: 28 to 156 neurons a layer against 64.

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 64.5 from the identity; it keeps growing with the budget (41.4, 64.5, 101 at 1, 2 and 4 times).
- (o) Share of kept neurons inside own-count top-k 0.688: unchanged by length (0.72 at every budget). The per-neuron thresholds do not drift further towards magnitude ranking when trained longer.
- (o) The highest rate is the worst at every budget and still falls fastest at the end: it is held back until the schedule decays.

## 7. Verdict

- **reference.** Test KL at exactly K 0.4074. A point of the joint arm's curve (-7.1% against the baseline on test); under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

