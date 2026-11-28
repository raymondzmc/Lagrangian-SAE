# Postmortem: il17-topk-rcorr-fresh-b1-lr0.0003-K1792-s42

Set-up check on Qwen3-1.7B (no new method): the baseline's rate grid at 64 and 128 neurons a layer and the data-order pair, 20,000 fresh contexts (5.1M tokens), 5,000 updates of two half-batches of 2 contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact at every token (top-k). No non-finite value; 23 of 139 windows hold a spike (one training batch at twice the mean before it and six standard deviations out) [digest c].
- (o) **Under-trained:** validation_kl changes by -7.6% over the last 20% of tokens.
- (o) Validation 5.3% below training over the last 10% of steps: no memorising on fresh text.

## 2. Timeline

- (o) The re-mixing matrix reaches 90% of its final change at step 2250 of 5,000 [digest e]; nothing else trains.

## 3. Comparison

- (o) **0.6673 at exactly K** (64 a layer, 20,000 contexts). The grid at this count: 3e-05: 0.5689, 0.0001: 0.5480, 0.0003: 0.6673. +21.8% against the best (0.0001).
- (o) The data order alone moves the baseline at 64 a layer and rate 1e-4 by 4.7% (0.5480 and 0.5739): a difference between two rates smaller than that is not resolved by one run each.

## 4. Predictions

- 1e-4 is the best of the three: **confirmed** at this count (best: 0.0001).
- Still improving at the end: **confirmed** (-7.6% over the last 20% of tokens).
- Validation not above training by more than 2%: **confirmed** (-5.3%).

## 5. Where the gap comes from

- (o) By token: 0.563 after frequent tokens, 0.698 after rare ones; 0.801 on positions 1 to 15 [logq, step 5000]. The best rate at this count: 0.473, 0.544, 0.780.

## 6. Surprises

- (o) Spike windows by rate at this count: 3e-05: 0, 0.0001: 13, 0.0003: 23. (i) The batches are the same in the three runs, so the spikes at 1e-4 and 3e-4 come from the rate with 4 contexts an update, not from hard batches.
- (o) The bypass carries 0.0446 of the output's norm at the end; it grows with the rate (3e-05: 0.0151, 0.0001: 0.0232, 0.0003: 0.0446).

## 7. Verdict

- **reference.** Test KL at exactly K 0.6590 at 20,000 contexts. Not the baseline's rate at this count (0.0001 is, on validation).

