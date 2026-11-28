# Postmortem: il06-joint-fresh-b1-lr0.0003-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count -0.2% from K (1789). No non-finite value; 5 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -8.5% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 1.1% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2250 of 5000; thresholds at 90% of their movement at step 1400 [digest e].

## 3. Comparison

- (o) **0.4275 at exactly K** after 40,000 contexts at rate 0.0003. The three rates at this budget: 0.4163 at 3e-05, 0.3807 at 0.0001, 0.4275 at 0.0003; the best is 0.0001.
- (o) **Against the baseline at the same rate and budget (0.4811): -11.1%** at matched tokens. Final slopes over the last 20% of tokens: -8.5% (this run), -8.3% (baseline).
- (o) Each arm at its best rate at this budget: joint 0.3807 (0.0001) against baseline 0.4304 (0.0001): -11.6%.

## 4. Predictions

- Validation above training by no more than 2%: **confirmed** (-1.1%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-8.5%).
- The count ends within 1% of K: **confirmed** (-0.2%).
- The lead as the budget grows, at this rate: -11.1% at 1 times, -7.2% at 2 times, -6.6% at 4 times.

## 5. Where the gap comes from

- (o) By position: 0.499 on positions 1 to 15, 0.386, 0.446 and 0.396 after. By token: 0.383 after frequent tokens, 0.440 after rare [logq, final step].
- (o) Against the baseline at this rate and budget: 0.383 against 0.401 after frequent tokens, 0.440 against 0.514 after rare ones. By layer: 28 to 149 neurons a layer against 64.

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 41.4 from the identity; it keeps growing with the budget (41.4, 64.5, 101 at 1, 2 and 4 times).
- (o) Share of kept neurons inside own-count top-k 0.693: unchanged by length (0.72 at every budget). The per-neuron thresholds do not drift further towards magnitude ranking when trained longer.
- (o) The highest rate is the worst at every budget and still falls fastest at the end: it is held back until the schedule decays.

## 7. Verdict

- **reference.** Test KL at exactly K 0.4227. A point of the joint arm's curve (-11.6% against the baseline on test); under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

