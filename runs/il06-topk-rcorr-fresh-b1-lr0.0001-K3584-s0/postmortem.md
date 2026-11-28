# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s0

Round 4: confirmation of the change round 3 kept (thresholds measured in the layer's cut-off, rate 0.005), on part B's set-up at 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count exact. No non-finite value; 12 spike windows.
- (o) **Under-trained:** -6.6% over the last 20% of tokens.
- (o) Validation 3.8% below training.

## 2. Timeline

- (o) As seed 42's.

## 3. Comparison

- (o) **0.3379 at exactly K** (128 a layer, seed 0); seed 42 is at 0.3339: +1.2%.

## 4. Predictions

- Within 3% of seed 42: **confirmed**.

## 5. Where the gap comes from

- (o) Not looked at: a baseline seed.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3359. The baseline's seed 0 at 128 a layer.

