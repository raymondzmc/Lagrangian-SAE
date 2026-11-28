# Postmortem: il06-joint-fresh-b1-lr0.0001-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count -0.3% from K (1786). No non-finite value; 6 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -4.9% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 0.3% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2450 of 5000; thresholds at 90% of their movement at step 1900 [digest e].

## 3. Comparison

- (o) **0.3807 at exactly K** after 40,000 contexts at rate 0.0001. The three rates at this budget: 0.4163 at 3e-05, 0.3807 at 0.0001, 0.4275 at 0.0003; the best is 0.0001.
- (o) **Against the baseline at the same rate and budget (0.4304): -11.6%** at matched tokens. Final slopes over the last 20% of tokens: -4.9% (this run), -3.7% (baseline).
- (o) Each arm at its best rate at this budget: joint 0.3807 (0.0001) against baseline 0.4304 (0.0001): -11.6%.

## 4. Predictions

- Within 2% of the same run on the old 40,000 contexts (0.3793): **confirmed** (+0.4%).
- Validation above training by no more than 2%: **confirmed** (-0.3%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-4.9%).
- The count ends within 1% of K: **confirmed** (-0.3%).
- The lead as the budget grows, at this rate: -11.6% at 1 times, -14.7% at 2 times, -11.0% at 4 times.

## 5. Where the gap comes from

- (o) By position: 0.507 on positions 1 to 15, 0.365, 0.409 and 0.354 after. By token: 0.351 after frequent tokens, 0.405 after rare [logq, final step].
- (o) Against the baseline at this rate and budget: 0.351 against 0.369 after frequent tokens, 0.405 against 0.472 after rare ones. By layer: 26 to 147 neurons a layer against 64.

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 15.8 from the identity; it keeps growing with the budget (15.8, 24.1, 35.9 at 1, 2 and 4 times).
- (o) Share of kept neurons inside own-count top-k 0.725: unchanged by length (0.72 at every budget). The per-neuron thresholds do not drift further towards magnitude ranking when trained longer.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3769. A point of the joint arm's curve (-12.0% against the baseline on test); under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

