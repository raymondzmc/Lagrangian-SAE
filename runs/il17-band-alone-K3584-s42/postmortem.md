# Postmortem: il17-band-alone-K3584-s42

The percentile-band mask as published (M3 (P)), nothing trained, Qwen3-1.7B, seed 42, 128 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 2407 against K 3584, -32.8%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 6.36 nats
- (o) step 0: active_count never settles within 1% of K

## 3. Comparison

- (o) **Validation KL at exactly K 5.6685**; top-k + trained correction of this count and seed 0.4049 (+1300.0%); the method 0.3487 (+1525.7%).
- (o) As fitted the mask keeps 93.9 a layer (2.2 to 276.0 by layer); the factors that bring each layer to 128 run from 0.270 to 1.251; the one common factor is 0.897.

## 4. Predictions

- Worse than top-k alone at this budget: Top-k alone at this budget is 2.82 nats; this run is 5.38 (worse; on Qwen3-0.6B it was worse at every budget).

## 5. Where the gap comes from

- (o) The kept set shares little with magnitude ranking: its overlap with top-k of the same count on the probe batch is 0.221 (digest f, step 0).
- (o) One layer masked by itself costs 0.116 nats at layer 0 and 0.0322 at the median layer; the layers' own costs add up to 1.09 nats, and all of them masked together cost 6.36 on the same batch (digest g).
- (o) With every layer masked, the layer that keeps fewest keeps 2.2 against the 128 it was fitted for.
- (i) As on Qwen3-0.6B: every neuron is kept on the same share of tokens whatever its size, so the budget does not go to the neurons that move the output most.

## 6. Surprises

- (o) Top-k alone at this budget is 2.82 nats; this run is 5.38 (worse; on Qwen3-0.6B it was worse at every budget).
- (o) The count as fitted is 93.9 a layer against 128.

## 7. Verdict

- **baseline.** Test KL at exactly K 5.3837; the method 0.3498 (-93.5% against this run); top-k + trained correction 0.4063. With the total at K by one common factor: 5.7945. M3 (P) at 128 a layer on Qwen3-1.7B, as published.
