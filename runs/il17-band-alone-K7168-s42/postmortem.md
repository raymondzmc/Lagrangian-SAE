# Postmortem: il17-band-alone-K7168-s42

The percentile-band mask as published (M3 (P)), nothing trained, Qwen3-1.7B, seed 42, 256 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 4500 against K 7168, -37.2%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 5.62 nats
- (o) step 0: active_count never settles within 1% of K

## 3. Comparison

- (o) **Validation KL at exactly K 4.1360**; top-k + trained correction of this count and seed 0.2952 (+1301.3%); the method 0.2582 (+1502.1%).
- (o) As fitted the mask keeps 175.6 a layer (8.6 to 346.0 by layer); the factors that bring each layer to 256 run from 0.336 to 1.129; the one common factor is 0.872.

## 4. Predictions

- Worse than top-k alone at this budget: Top-k alone at this budget is 1.29 nats; this run is 4.06 (worse; on Qwen3-0.6B it was worse at every budget).

## 5. Where the gap comes from

- (o) The kept set shares little with magnitude ranking: its overlap with top-k of the same count on the probe batch is 0.269 (digest f, step 0).
- (o) One layer masked by itself costs 0.084 nats at layer 0 and 0.0237 at the median layer; the layers' own costs add up to 0.81 nats, and all of them masked together cost 5.62 on the same batch (digest g).
- (o) With every layer masked, the layer that keeps fewest keeps 8.6 against the 256 it was fitted for.
- (i) As on Qwen3-0.6B: every neuron is kept on the same share of tokens whatever its size, so the budget does not go to the neurons that move the output most.

## 6. Surprises

- (o) Top-k alone at this budget is 1.29 nats; this run is 4.06 (worse; on Qwen3-0.6B it was worse at every budget).
- (o) The count as fitted is 175.6 a layer against 256.

## 7. Verdict

- **baseline.** Test KL at exactly K 4.0576; the method 0.2593 (-93.6% against this run); top-k + trained correction 0.2958. With the total at K by one common factor: 4.2235. M3 (P) at 256 a layer on Qwen3-1.7B, as published.
