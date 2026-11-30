# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s0

Seeds 0 and 1 at 32 and 256 a layer, so that "not worse on average" rests on three seeds: the tracked cut-off baseline, 256 a layer, seed 0, Qwen3-1.7B, 20,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed.

## 1. Health

- (o) Scale at scoring 0.997; no non-finite value; 4 spike windows.
- (o) **Under-trained:** validation_kl changes by -0.6% over the last 20% of tokens.
- (o) Validation 5.4% below training over the last 10% of steps.

## 2. Timeline

- (o) As seed 42's (digest e).

## 3. Comparison

- (o) **0.2653 at K on average; seed 42 of this arm is at 0.2646: +0.3%.** Against this seed's top-k with the correction (0.2924): -9.3%.

## 4. Predictions

- Within 5% of seed 42's run of this arm: **confirmed** (+0.3%).
- The order of the three arms is seed 42's (the frozen form lowest, then the cut-off, then top-k): **confirmed** on this seed.

## 5. Where the gap comes from

- (o) Not broken down: a further seed of a setting already located.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL 0.2670: -9.0% against this seed's top-k with the correction (0.2934). Still improving at the end.
