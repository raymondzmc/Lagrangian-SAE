# Postmortem: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42

Set-up check on Qwen3-1.7B (no new method): the baseline's rate grid at 64 and 128 neurons a layer and the data-order pair, 20,000 fresh contexts (5.1M tokens), 5,000 updates of two half-batches of 2 contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact at every token (top-k). No non-finite value; 0 of 139 windows hold a spike (one training batch at twice the mean before it and six standard deviations out) [digest c].
- (o) **Under-trained:** validation_kl changes by -5.4% over the last 20% of tokens.
- (o) Validation 5.6% below training over the last 10% of steps: no memorising on fresh text.

## 2. Timeline

- (o) The re-mixing matrix reaches 90% of its final change at step 2500 of 5,000 [digest e]; nothing else trains.

## 3. Comparison

- (o) **0.4049 at exactly K** (128 a layer, 20,000 contexts). The grid at this count: 3e-05: 0.4049, 0.0001: 0.4363, 0.0003: 0.5933. This is the best of the three, -7.2% against the next.
- (o) The data order alone moves the baseline at 64 a layer and rate 1e-4 by 4.7% (0.5480 and 0.5739): a difference between two rates smaller than that is not resolved by one run each.

## 4. Predictions

- 1e-4 is the best of the three: **refuted** at this count (best: 3e-05); the grid is extended down by one value, to 1e-5, as the prediction said.
- Still improving at the end: **confirmed** (-5.4% over the last 20% of tokens).
- Validation not above training by more than 2%: **confirmed** (-5.6%).

## 5. Where the gap comes from

- (o) By token: 0.345 after frequent tokens, 0.412 after rare ones; 0.481 on positions 1 to 15 [logq, step 5000]. The best rate at this count: 0.345, 0.412, 0.481.

## 6. Surprises

- (o) Spike windows by rate at this count: 3e-05: 0, 0.0001: 23, 0.0003: 15. (i) The batches are the same in the three runs, so the spikes at 1e-4 and 3e-4 come from the rate with 4 contexts an update, not from hard batches.
- (o) The bypass carries 0.0125 of the output's norm at the end; it grows with the rate (3e-05: 0.0125, 0.0001: 0.0220, 0.0003: 0.0430).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4063 at 20,000 contexts, slope -5.4% over the last 20% of tokens (under-trained). Best of the three on validation and at the edge of the grid: 1e-5 is run next, and the baseline's rate at this count is the best of the four.

