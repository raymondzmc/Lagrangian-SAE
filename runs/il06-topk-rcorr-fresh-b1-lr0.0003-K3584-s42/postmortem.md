# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0003-K3584-s42

A reference run of the two existing arms (no new method), on the set-up part B fixed: 8 contexts an update, 40,000 fresh contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines (B1): 4.3% for one seed, 2.9% for three-seed means.

## 1. Health

- (o) Count exact. No non-finite value; 8 spike windows.
- (o) **Under-trained**: validation_kl changes by -7.5% over the last 20% of tokens.
- (o) Validation 1.2% above training over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2100 of 5000 [digest e].

## 3. Comparison

- (o) **0.4018 at exactly K** (128 a layer, rate 0.0003, seed 42).

## 4. Predictions

- The grid's order is read in the round log, once all three rates are in.

## 5. Where the gap comes from

- (o) By position: 0.540 on positions 1 to 15, 0.378, 0.427, 0.368 after. By token: 0.341 after frequent tokens, 0.444 after rare [logq, final step].

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3960. Under-trained; read with the other reference runs in the round log.

