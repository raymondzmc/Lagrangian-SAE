# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s1

Top-k with the trained correction, seed 1, 256 a layer, 40,000 fresh contexts: a baseline seed for three-seed means at 32 and 256. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed.

## 1. Health

- (o) Count exact at every token. No non-finite value; 13 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.2% over the last 20% of tokens.
- (o) Validation 3.5% below training over the last 10% of steps.

## 2. Timeline

- (o) As seed 42's: only the correction trains.

## 3. Comparison

- (o) **0.2556 at exactly K; seed 42 is at 0.2612: -2.1%.**

## 4. Predictions

- Within 3% of seed 42: **confirmed** (-2.1%).

## 5. Where the gap comes from

- (o) Not looked at: a baseline seed.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.2537. Top-k's seed 1 at 256 a layer.
