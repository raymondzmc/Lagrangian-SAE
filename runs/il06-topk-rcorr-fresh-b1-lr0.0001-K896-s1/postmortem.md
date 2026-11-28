# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s1

Top-k with the trained correction, seed 1, 32 a layer, 40,000 fresh contexts: a baseline seed for three-seed means at 32 and 256. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed.

## 1. Health

- (o) Count exact at every token. No non-finite value; 2 spike windows.
- (o) **Under-trained:** validation_kl changes by -3.0% over the last 20% of tokens.
- (o) Validation 0.8% above training over the last 10% of steps.

## 2. Timeline

- (o) As seed 42's: only the correction trains.

## 3. Comparison

- (o) **0.5523 at exactly K; seed 42 is at 0.5481: +0.8%.**

## 4. Predictions

- Within 3% of seed 42: **confirmed** (+0.8%).

## 5. Where the gap comes from

- (o) Not looked at: a baseline seed.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5483. Top-k's seed 1 at 32 a layer.
