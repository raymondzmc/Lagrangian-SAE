# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s1

Seeds 0 and 1 at 32 and 256 a layer, so that "not worse on average" rests on three seeds: the frozen form, 32 a layer, seed 1, Qwen3-0.6B, 40,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed.

## 1. Health

- (o) Scale at scoring 1.004; no non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.4% over the last 20% of tokens.
- (o) Validation 2.7% below training over the last 10% of steps.

## 2. Timeline

- (o) As seed 42's (digest e).

## 3. Comparison

- (o) **0.4549 at K on average; seed 42 of this arm is at 0.4585: -0.8%.** Against this seed's top-k with the correction (0.5523): -17.6%. Against this seed's cut-off baseline (0.5159): -11.8%.

## 4. Predictions

- Within 5% of seed 42's run of this arm: **confirmed** (-0.8%).
- The order of the three arms is seed 42's (the frozen form lowest, then the cut-off, then top-k): **confirmed** on this seed.

## 5. Where the gap comes from

- (o) Not broken down: a further seed of a setting already located.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.4521: -17.5% against this seed's top-k with the correction (0.5483), -11.9% against this seed's cut-off baseline (0.5131). Still improving at the end.
