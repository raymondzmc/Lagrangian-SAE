# Postmortem: il8-topk-alone-ck-K9216-s42

Top-k alone with its checkpoint kept (the paper's reference row), Qwen3-8B, seed 42, 256 a layer, 0 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: yes (active_count 9216 against K 9216, +0.0%)
- (o) NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- (o) still improving at the end: not measured
- (o) train-validation gap: not measured

## 2. Timeline

- (o) step 0: best validation_kl on the probe batch: 4.05 nats
- (o) step 0: active_count within 1% of K from here on

## 3. Comparison

- (o) **Validation KL at exactly K 3.9515**; top-k + trained correction of this count and seed 0.4980 (+693.5%); the method 0.4542 (+770.0%).

## 4. Predictions

- Far above every trained arm: **confirmed** (3.95 against top-k + trained correction's 0.4980).

## 5. Where the gap comes from

- (o) Not looked at: a reference row with nothing trained.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **reference.** Test KL at exactly K 3.9455; the method 0.4552 (-88.5% against this run); top-k + trained correction 0.4934. Top-k alone at 256 a layer on Qwen3-8B, for the tables' reference row.
