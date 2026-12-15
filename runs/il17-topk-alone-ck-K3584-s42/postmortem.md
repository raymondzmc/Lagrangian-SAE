# Postmortem: il17-topk-alone-ck-K3584-s42

Top-k alone with its checkpoint kept (the paper's reference row), Qwen3-1.7B, seed 42, 128 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 3584 against K 3584, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 2.40 nats
- (o) step 0: active_count within 1% of K from here on

## 3. Comparison

- (o) **Validation KL at exactly K 3.0124**; top-k + trained correction of this count and seed 0.4049 (+644.0%); the method 0.3487 (+763.9%).

## 4. Predictions

- Far above every trained arm: **confirmed** (3.01 against top-k + trained correction's 0.4049).

## 5. Where the gap comes from

- (o) Not looked at: a reference row with nothing trained.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **reference.** Test KL at exactly K 2.8206; the method 0.3498 (-87.6% against this run); top-k + trained correction 0.4063. Top-k alone at 128 a layer on Qwen3-1.7B, for the tables' reference row.
