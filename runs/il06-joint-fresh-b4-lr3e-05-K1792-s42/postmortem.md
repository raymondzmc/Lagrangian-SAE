# Postmortem: il06-joint-fresh-b4-lr3e-05-K1792-s42

Part B4 of Amendment 1: a point of a learning curve. Sections 1 to 6 were written from the digest and `scripts/logq.py` before this run's test KL was read. (o) observed, (i) inferred. Noise: a single-seed difference under 4.3% is not distinguishable (B1).

## 1. Health

- (o) Count -0.0% from K (1791). No non-finite value; 3 spike windows [digest c].
- (o) **Under-trained** by the amendment's rule: validation_kl changes by -3.0% of itself over the last 20% of tokens (the digest's flag uses the last 10% of steps).
- (o) Validation 0.6% below training over the last 10% of steps: on fresh text nothing is memorised (round 2's second pass over old text showed +10.6%).

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 9900 of 20000; thresholds at 90% of their movement at step 5450 [digest e].

## 3. Comparison

- (o) **0.3146 at exactly K** after 160,000 contexts at rate 3e-05. The three rates at this budget: 0.3146 at 3e-05, 0.3125 at 0.0001, 0.3867 at 0.0003; the best is 0.0001.
- (o) Against the same rate at half the tokens (0.3583): -12.2%.
- (o) **Against the baseline at the same rate and budget (0.3608): -12.8%** at matched tokens. Final slopes over the last 20% of tokens: -3.0% (this run), -1.2% (baseline).
- (o) Each arm at its best rate at this budget: joint 0.3125 (0.0001) against baseline 0.3510 (0.0001): -11.0%.

## 4. Predictions

- Lower than the same rate at 2 times the tokens: **confirmed** (-12.2%).
- Validation above training by no more than 2%: **confirmed** (-0.6%).
- Converged by the rule (under 1% over the last 20% of tokens): **no** (-3.0%).
- The count ends within 1% of K: **confirmed** (-0.0%).
- The lead as the budget grows, at this rate: -11.0% at 1 times, -13.8% at 2 times, -12.8% at 4 times.

## 5. Where the gap comes from

- (o) By position: 0.383 on positions 1 to 15, 0.296, 0.325 and 0.301 after. By token: 0.292 after frequent tokens, 0.329 after rare [logq, final step].
- (o) Against the baseline at this rate and budget: 0.292 against 0.308 after frequent tokens, 0.329 against 0.392 after rare ones. By layer: 19 to 168 neurons a layer against 64.

## 6. Surprises

- (o) The re-mixing matrix ends at a norm of 14.5 from the identity; it keeps growing with the budget (6.43, 9.75, 14.5 at 1, 2 and 4 times).
- (o) Share of kept neurons inside own-count top-k 0.743: unchanged by length (0.72 at every budget). The per-neuron thresholds do not drift further towards magnitude ranking when trained longer.

## 7. Verdict

- **reference.** Test KL at exactly K 0.3144. A point of the joint arm's curve (-12.4% against the baseline on test); under-trained, so it decides no comparison alone. Read with the whole grid in the round log (B5).

