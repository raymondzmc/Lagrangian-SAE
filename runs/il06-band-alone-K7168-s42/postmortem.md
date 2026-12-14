# Postmortem: il06-band-alone-K7168-s42

The percentile-band mask as published (M3 (P)), nothing trained, seed 42, 256 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 6071 against K 7168, -15.3%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 2.09 nats
- (o) step 0: active_count never settles within 1% of K

## 3. Comparison

- (o) **Validation KL at exactly K 1.7355**; top-k + trained correction of this count and seed 0.2612 (+564.4%); the method 0.2271 (+664.3%).
- (o) As fitted the mask keeps 217.2 a layer (62.8 to 316.1 by layer); the factors that bring each layer to 256 run from 0.597 to 1.097; the one common factor is 0.938.

## 4. Predictions

- The count with every layer masked is above K before any rescaling: **refuted** (217.2 a layer against 256; 62.8 to 316.1 by layer).
- Far above every arm with a trained correction: **confirmed** (1.7355 against top-k + trained correction's 0.2612).

## 5. Where the gap comes from

- (o) The kept set shares little with magnitude ranking: its overlap with top-k of the same count on the probe batch is 0.383 (digest f, step 0).
- (o) One layer masked by itself costs 0.066 nats at layer 0 and 0.0199 at the median layer; the layers' own costs add up to 0.72 nats, and all of them masked together cost 2.09 on the same batch (digest g).
- (o) With every layer masked, the layer that keeps fewest keeps 62.8 against the 256 it was fitted for: activations move into their bands once the earlier layers are masked.
- (i) Every neuron is kept on the same share of tokens whatever its size, so a token's budget goes to the neurons that are unusual for themselves, not to those that move the output most. The rule is not mis-implemented: at the report's own P25 to P75 band (half of all activations ablated) it costs 0.12 nats (`il06-band-alone-home-p25-p75-s42`).

## 6. Surprises

- (o) Worse than top-k alone (2.63 nats at 64 a layer, 1.49 at 128), which neither the lead author's prediction nor mine expected.
- (o) The count as fitted is 217.2 a layer against 256, with the late layers far under it and the middle ones over it.

## 7. Verdict

- **baseline.** Test KL at exactly K 1.7312; the method 0.2236 (-87.1% against this run); top-k + trained correction 0.2565. With the total at K by one common factor: 1.6642. M3 (P) at 256 a layer, as published.
