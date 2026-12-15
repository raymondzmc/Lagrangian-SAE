# Postmortem: il17-topk-alone-ck-K896-s42

Top-k alone with its checkpoint kept (the paper's reference row), Qwen3-1.7B, seed 42, 32 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 7.40 nats
- (o) step 0: active_count within 1% of K from here on

## 3. Comparison

- (o) **Validation KL at exactly K 8.0035**; top-k + trained correction of this count and seed 0.7120 (+1024.0%); the method 0.6305 (+1169.5%).

## 4. Predictions

- Far above every trained arm: **confirmed** (8.00 against top-k + trained correction's 0.7120).

## 5. Where the gap comes from

- (o) Not looked at: a reference row with nothing trained.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **reference.** Test KL at exactly K 7.5563; the method 0.6288 (-91.7% against this run); top-k + trained correction 0.7084. Top-k alone at 32 a layer on Qwen3-1.7B, for the tables' reference row.
