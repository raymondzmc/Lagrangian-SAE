# Postmortem: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s1

Seeds 0 and 1 at 32 and 256 a layer, so that "not worse on average" rests on three seeds: the frozen form, 256 a layer, seed 1, Qwen3-1.7B, 20,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed.

## 1. Health

- (o) Scale at scoring 0.998; no non-finite value; 10 spike windows.
- (o) **Under-trained:** validation_kl changes by -7.6% over the last 20% of tokens.
- (o) Validation 3.3% below training over the last 10% of steps.

## 2. Timeline

- (o) As seed 42's (digest e).

## 3. Comparison

- (o) **0.2589 at K on average; seed 42 of this arm is at 0.2582: +0.3%.** Against this seed's top-k with the correction (0.2970): -12.8%. Against this seed's cut-off baseline (0.2658): -2.6%.

## 4. Predictions

- Within 5% of seed 42's run of this arm: **confirmed** (+0.3%).
- The order of the three arms is seed 42's (the frozen form lowest, then the cut-off, then top-k): **confirmed** on this seed.

## 5. Where the gap comes from

- (o) Not broken down: a further seed of a setting already located.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.2593: -12.9% against this seed's top-k with the correction (0.2976), -2.6% against this seed's cut-off baseline (0.2663). Still improving at the end.
