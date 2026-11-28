# Postmortem: il06-topk-rcorr-fresh-b1-lr3e-05-K3584-s42

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count exact. No non-finite value; 0 spike windows.
- (o) Flat by the rule: validation_kl changes by -0.2% over the last 20% of tokens.
- (o) Validation 4.8% below training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2550 of 5000 [digest e].

## 3. Comparison

- (o) **0.3383 at exactly K** (128 a layer, rate 3e-05, seed 42).

## 4. Predictions

- The grid's order is read in the round log, once all three rates are in.

## 5. Where the gap comes from

- (o) By position: 0.432 on positions 1 to 15, 0.303, 0.317, 0.321 after. By token: 0.289 after frequent tokens, 0.354 after rare [logq, final step].

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3369. read with the other reference runs in the round log.

