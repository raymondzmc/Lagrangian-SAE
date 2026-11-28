# Postmortem: il06-topk-rcorr-lr0.0001-order0-K1792-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact. No non-finite value; 6 spike windows.
- (o) **Under-trained:** validation_kl falls by 1.37% over the last 10% of steps.
- (o) Validation 0.7% below training.

## 2. Timeline

- (o) Re-mixing matrix at 90% at step 2,350 (reference 2,400) [digest e].

## 3. Comparison

- (o) **0.4406 at exactly K against the reference's 0.4345: 1.4% higher.** On the probe batch the two differ by more at single points (0.674 against 0.597 at 6,400 contexts) and by 1.4% at the end (0.435 against 0.429): the 8-context probe is noisier than the 592-context validation.

## 4. Predictions

- Within 3% of the reference: **confirmed** (1.4%).

## 5. Where the gap comes from

- (o) By layer: layer 1 alone costs 0.555 nats here against 0.07 in the reference [per-layer single_layer_kl, step 5000]. A layer read alone depends strongly on the data order; the whole-model KL does not.

## 6. Surprises

- (o) The single-layer read is unstable between two runs that differ only in data order. It should not be used to compare runs layer by layer (i).

## 7. Verdict

- **reference.** Test KL 0.4385, 1.4% above the reference's 0.4325. B1: the data order moves the baseline by 1.4% in validation and in test KL.

