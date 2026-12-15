# Postmortem: il8-band-alone-K9216-s42

The percentile-band mask as published (M3 (P)), nothing trained, Qwen3-8B, seed 42, 256 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 10923 against K 9216, +18.5%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 6.76 nats
- (o) step 0: active_count never settles within 1% of K

## 3. Comparison

- (o) **Validation KL at exactly K 6.1262**; top-k + trained correction of this count and seed 0.4980 (+1130.2%); the method 0.4542 (+1248.7%).
- (o) As fitted the mask keeps 334.3 a layer (7.0 to 2324.8 by layer); the factors that bring each layer to 256 run from 0.351 to 1.493; the one common factor is 1.112.

## 4. Predictions

- Worse than top-k alone at this budget: Top-k alone at this budget is 3.95 nats; this run is 6.06 (worse; on Qwen3-0.6B it was worse at every budget).

## 5. Where the gap comes from

- (o) The kept set shares little with magnitude ranking: its overlap with top-k of the same count on the probe batch is 0.162 (digest f, step 0).
- (o) One layer masked by itself costs 0.142 nats at layer 0 and 0.0183 at the median layer; the layers' own costs add up to 0.83 nats, and all of them masked together cost 6.76 on the same batch (digest g).
- (o) With every layer masked, the layer that keeps fewest keeps 7.0 against the 256 it was fitted for.
- (i) As on Qwen3-0.6B: every neuron is kept on the same share of tokens whatever its size, so the budget does not go to the neurons that move the output most.

## 6. Surprises

- (o) Top-k alone at this budget is 3.95 nats; this run is 6.06 (worse; on Qwen3-0.6B it was worse at every budget).
- (o) The count as fitted is 334.3 a layer against 256.

## 7. Verdict

- **baseline.** Test KL at exactly K 6.0611; the method 0.4552 (-92.5% against this run); top-k + trained correction 0.4934. With the total at K by one common factor: 6.5435. M3 (P) at 256 a layer on Qwen3-8B, as published.
