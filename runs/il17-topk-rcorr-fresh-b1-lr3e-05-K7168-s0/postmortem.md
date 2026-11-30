# Postmortem: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s0

Seeds 0 and 1 at 32 and 256 a layer, so that "not worse on average" rests on three seeds: top-k with the trained correction, 256 a layer, seed 0, Qwen3-1.7B, 20,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed.

## 1. Health

- (o) Scale at scoring 1.000; no non-finite value; 2 spike windows.
- (o) **Under-trained:** validation_kl changes by -1.8% over the last 20% of tokens.
- (o) Validation 1.6% below training over the last 10% of steps.

## 2. Timeline

- (o) As seed 42's (digest e).

## 3. Comparison

- (o) **0.2924 at K; seed 42 of this arm is at 0.2952: -0.9%.**

## 4. Predictions

- Within 5% of seed 42's run of this arm: **confirmed** (-0.9%).
- The order of the three arms is seed 42's (the frozen form lowest, then the cut-off, then top-k): **confirmed** on this seed.

## 5. Where the gap comes from

- (o) Not broken down: a further seed of a setting already located.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL 0.2934. Still improving at the end.
