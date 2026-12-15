# Postmortem: il8-band-alone-K2304-s42

The percentile-band mask as published (M3 (P)), nothing trained, Qwen3-8B, seed 42, 64 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 8076 against K 2304, +250.5%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 7.20 nats
- (o) step 0: active_count never settles within 1% of K

## 3. Comparison

- (o) **Validation KL at exactly K 6.6249**; top-k + trained correction of this count and seed 0.7255 (+813.2%); the method 0.6464 (+924.9%).
- (o) As fitted the mask keeps 240.0 a layer (1.5 to 2263.3 by layer); the factors that bring each layer to 64 run from 0.356 to 1.496; the one common factor is 1.320.

## 4. Predictions

- Worse than top-k alone at this budget: Top-k alone at this budget is 5.76 nats; this run is 6.56 (worse; on Qwen3-0.6B it was worse at every budget).

## 5. Where the gap comes from

- (o) The kept set shares little with magnitude ranking: its overlap with top-k of the same count on the probe batch is 0.070 (digest f, step 0).
- (o) One layer masked by itself costs 0.562 nats at layer 0 and 0.0267 at the median layer; the layers' own costs add up to 1.61 nats, and all of them masked together cost 7.20 on the same batch (digest g).
- (o) With every layer masked, the layer that keeps fewest keeps 1.5 against the 64 it was fitted for.
- (i) As on Qwen3-0.6B: every neuron is kept on the same share of tokens whatever its size, so the budget does not go to the neurons that move the output most.

## 6. Surprises

- (o) Top-k alone at this budget is 5.76 nats; this run is 6.56 (worse; on Qwen3-0.6B it was worse at every budget).
- (o) The count as fitted is 240.0 a layer against 64.

## 7. Verdict

- **baseline.** Test KL at exactly K 6.5625; the method 0.6456 (-90.2% against this run); top-k + trained correction 0.7245. With the total at K by one common factor: 7.0693. M3 (P) at 64 a layer on Qwen3-8B, as published.
