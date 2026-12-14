# Postmortem: il06-topk-alone-ck-K896-s42

Top-k alone with its checkpoint kept (the paper's reference row), seed 42, 32 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 3.98 nats
- (o) step 0: active_count within 1% of K from here on

## 3. Comparison

- (o) **Validation KL at exactly K 3.8571**; top-k + trained correction of this count and seed 0.5481 (+603.7%); the method 0.4585 (+741.2%).

## 4. Predictions


## 5. Where the gap comes from

- (o) Not looked at: a reference row with nothing trained.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **reference.** Test KL at exactly K 3.8514; the method 0.4544 (-88.2% against this run); top-k + trained correction 0.5413. Top-k alone at 32 a layer, kept for its benchmark scores.
