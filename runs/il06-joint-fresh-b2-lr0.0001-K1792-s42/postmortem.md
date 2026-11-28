# Postmortem: il06-joint-fresh-b2-lr0.0001-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count -1.2% from K (1770). No non-finite value; 5 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -6.3% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 2.3% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 4550 of 10000; thresholds at 90% of their movement at step 3400 [digest e].

## 3. Comparison

- (o) **0.3394 at exactly K** after 80,000 contexts at rate 0.0001. The three rates at this budget: 0.3583 at 3e-05, 0.3394 at 0.0001, 0.4090 at 0.0003; the best is 0.0001.
- (o) Against the same rate at half the tokens (0.3807): -10.8%.
- (o) **Against the baseline at the same rate and budget (0.3978): -14.7%** at matched tokens. Final slopes over the last 20% of tokens: -6.3% (this run), -3.7% (baseline).
- (o) Each arm at its best rate at this budget: joint 0.3394 (0.0001) against baseline 0.3978 (0.0001): -14.7%.

## 4. Predictions

- Lower than the same rate at 1 times the tokens: **confirmed** (-10.8%).
- Validation above training by no more than 2%: **confirmed** (-2.3%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-6.3%).
- The count ends within 1% of K: **refuted** (-1.2%).
- The lead as the budget grows, at this rate: -11.6% at 1 times, -14.7% at 2 times, -11.0% at 4 times.

## 5. Where the gap comes from

- (o) By position: 0.448 on positions 1 to 15, 0.304, 0.345 and 0.325 after. By token: 0.302 after frequent tokens, 0.362 after rare [logq, final step].
- (o) Against the baseline at this rate and budget: 0.302 against 0.343 after frequent tokens, 0.362 against 0.442 after rare ones. By layer: 24 to 159 neurons a layer against 64.

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 24.1 from the identity; it keeps growing with the budget (15.8, 24.1, 35.9 at 1, 2 and 4 times).
- (o) Share of kept neurons inside own-count top-k 0.726: unchanged by length (0.72 at every budget). The per-neuron thresholds do not drift further towards magnitude ranking when trained longer.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3381. A point of the joint arm's curve (-14.3% against the baseline on test); under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

