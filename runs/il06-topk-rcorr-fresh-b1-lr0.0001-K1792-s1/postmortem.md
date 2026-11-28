# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s1

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count exact. No non-finite value; 7 spike windows.
- (o) **Under-trained**: validation_kl changes by -4.3% over the last 20% of tokens.
- (o) Validation 1.0% below training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2300 of 5000 [digest e].

## 3. Comparison

- (o) **0.4357 at exactly K** (64 a layer, rate 0.0001, seed 1).
- (o) Against seed 42 (0.4304): +1.2%.

## 4. Predictions

- Within 3% of seed 42: **confirmed**.

## 5. Where the gap comes from

- (o) By position: 0.549 on positions 1 to 15, 0.389, 0.416, 0.435 after. By token: 0.374 after frequent tokens, 0.479 after rare [logq, final step].

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4323. Under-trained; read with the other reference runs in the round log.

