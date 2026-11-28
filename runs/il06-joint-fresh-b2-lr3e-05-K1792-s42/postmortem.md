# Postmortem: il06-joint-fresh-b2-lr3e-05-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count -1.8% from K (1759). No non-finite value; 1 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -4.2% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 0.3% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 5250 of 10000; thresholds at 90% of their movement at step 3450 [digest e].

## 3. Comparison

- (o) **0.3583 at exactly K** after 80,000 contexts at rate 3e-05. The three rates at this budget: 0.3583 at 3e-05, 0.3394 at 0.0001, 0.4090 at 0.0003; the best is 0.0001.
- (o) Against the same rate at half the tokens (0.4163): -13.9%.
- (o) **Against the baseline at the same rate and budget (0.4159): -13.8%** at matched tokens. Final slopes over the last 20% of tokens: -4.2% (this run), -2.2% (baseline).
- (o) Each arm at its best rate at this budget: joint 0.3394 (0.0001) against baseline 0.3978 (0.0001): -14.7%.

## 4. Predictions

- Lower than the same rate at 1 times the tokens: **confirmed** (-13.9%).
- Validation above training by no more than 2%: **confirmed** (-0.3%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-4.2%).
- The count ends within 1% of K: **refuted** (-1.8%).
- The lead as the budget grows, at this rate: -11.0% at 1 times, -13.8% at 2 times, -12.8% at 4 times.

## 5. Where the gap comes from

- (o) By position: 0.497 on positions 1 to 15, 0.336, 0.379 and 0.345 after. By token: 0.333 after frequent tokens, 0.386 after rare [logq, final step].
- (o) Against the baseline at this rate and budget: 0.333 against 0.361 after frequent tokens, 0.386 against 0.448 after rare ones. By layer: 22 to 158 neurons a layer against 64.

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 9.75 from the identity; it keeps growing with the budget (6.43, 9.75, 14.5 at 1, 2 and 4 times).
- (o) Share of kept neurons inside own-count top-k 0.746: unchanged by length (0.72 at every budget). The per-neuron thresholds do not drift further towards magnitude ranking when trained longer.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3576. A point of the joint arm's curve (-13.7% against the baseline on test); under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

