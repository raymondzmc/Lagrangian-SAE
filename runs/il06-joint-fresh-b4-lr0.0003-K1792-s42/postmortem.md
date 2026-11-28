# Postmortem: il06-joint-fresh-b4-lr0.0003-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count -0.2% from K (1789). No non-finite value; 8 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -10.5% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 2.2% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 8400 of 20000; thresholds at 90% of their movement at step 5500 [digest e].

## 3. Comparison

- (o) **0.3867 at exactly K** after 160,000 contexts at rate 0.0003. The three rates at this budget: 0.3146 at 3e-05, 0.3125 at 0.0001, 0.3867 at 0.0003; the best is 0.0001.
- (o) Against the same rate at half the tokens (0.4090): -5.4%.
- (o) **Against the baseline at the same rate and budget (0.4139): -6.6%** at matched tokens. Final slopes over the last 20% of tokens: -10.5% (this run), -6.7% (baseline).
- (o) Each arm at its best rate at this budget: joint 0.3125 (0.0001) against baseline 0.3510 (0.0001): -11.0%.

## 4. Predictions

- Lower than the same rate at 2 times the tokens: **confirmed** (-5.4%).
- Validation above training by no more than 2%: **confirmed** (-2.2%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-10.5%).
- The count ends within 1% of K: **confirmed** (-0.2%).
- The lead as the budget grows, at this rate: -11.1% at 1 times, -7.2% at 2 times, -6.6% at 4 times.

## 5. Where the gap comes from

- (o) By position: 0.445 on positions 1 to 15, 0.344, 0.391 and 0.358 after. By token: 0.333 after frequent tokens, 0.401 after rare [logq, final step].
- (o) Against the baseline at this rate and budget: 0.333 against 0.355 after frequent tokens, 0.401 against 0.444 after rare ones. By layer: 23 to 166 neurons a layer against 64.

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 101 from the identity; it keeps growing with the budget (41.4, 64.5, 101 at 1, 2 and 4 times).
- (o) Share of kept neurons inside own-count top-k 0.664: unchanged by length (0.72 at every budget). The per-neuron thresholds do not drift further towards magnitude ranking when trained longer.
- (o) The highest rate is the worst at every budget and still falls fastest at the end: it is held back until the schedule decays.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3835. A point of the joint arm's curve (-6.5% against the baseline on test); under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

