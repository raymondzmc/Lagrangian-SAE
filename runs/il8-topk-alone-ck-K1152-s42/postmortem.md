# Postmortem: il8-topk-alone-ck-K1152-s42

Top-k alone with its checkpoint kept (the paper's reference row), Qwen3-8B, seed 42, 32 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 1152 against K 1152, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 6.25 nats
- (o) step 0: active_count within 1% of K from here on

## 3. Comparison

- (o) **Validation KL at exactly K 6.2824**; top-k + trained correction of this count and seed 0.8815 (+612.7%); the method 0.7716 (+714.2%).

## 4. Predictions

- Far above every trained arm: **confirmed** (6.28 against top-k + trained correction's 0.8815).

## 5. Where the gap comes from

- (o) Not looked at: a reference row with nothing trained.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **reference.** Test KL at exactly K 6.1872; the method 0.7698 (-87.6% against this run); top-k + trained correction 0.8784. Top-k alone at 32 a layer on Qwen3-8B, for the tables' reference row.
