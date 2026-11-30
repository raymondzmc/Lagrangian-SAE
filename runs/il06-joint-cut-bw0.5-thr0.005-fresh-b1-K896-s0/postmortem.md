# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s0

Seeds 0 and 1 at 32 and 256 a layer, so that "not worse on average" rests on three seeds: the frozen form, 32 a layer, seed 0, Qwen3-0.6B, 40,000 fresh contexts. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from validation numbers before the test KL was read. (o) observed.

## 1. Health

- (o) Scale at scoring 0.999; no non-finite value; 6 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.9% over the last 20% of tokens.
- (o) Validation 3.8% below training over the last 10% of steps.

## 2. Timeline

- (o) As seed 42's (digest e).

## 3. Comparison

- (o) **0.4622 at K on average; seed 42 of this arm is at 0.4585: +0.8%.** Against this seed's top-k with the correction (0.5489): -15.8%. Against this seed's cut-off baseline (0.5155): -10.3%.

## 4. Predictions

- Within 5% of seed 42's run of this arm: **confirmed** (+0.8%).
- The order of the three arms is seed 42's (the frozen form lowest, then the cut-off, then top-k): **confirmed** on this seed.

## 5. Where the gap comes from

- (o) Not broken down: a further seed of a setting already located.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **keep.** Test KL 0.4604: -15.8% against this seed's top-k with the correction (0.5468), -10.7% against this seed's cut-off baseline (0.5155). Still improving at the end.
