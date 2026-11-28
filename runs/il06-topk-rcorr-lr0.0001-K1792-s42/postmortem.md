# Postmortem: il06-topk-rcorr-lr0.0001-K1792-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact (1,792 = 64 a layer). No non-finite value; 4 spike windows.
- (o) **Under-trained:** validation_kl falls by 2.92% over the last 10% of steps [digest c].
- (o) Validation 1.2% below training.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2,400; best probe KL at the last step [digest e].

## 3. Comparison

- (o) 0.4345 at exactly K. Between the 1% baseline of round 1 (31 a layer, 0.557) and the 5% one (154 a layer, 0.309), as expected.
- (o) Of the three rates at 8 contexts an update it is the best: 0.4695 at 3e-5, 0.4345 at 1e-4, 0.4679 at 3e-4.
- (o) Probe KL at 6,400, 11,200, 21,600 and 40,000 contexts read: 0.597, 0.590, 0.518, 0.429.

## 4. Predictions

- Between 0.557 and 0.309: **confirmed** (0.4345).
- Still improving at the end: **confirmed** (2.92%).
- 1e-4 is the best of the three rates or within 3%: **confirmed** (best, by 7.7%).

## 5. Where the gap comes from

- (o) By position: 0.561 on positions 1 to 15, 0.40 to 0.43 after. By token: 0.375 after frequent tokens, 0.478 after rare. By layer: layer 0 alone costs 0.106 nats, the most [logq, step 5000].

## 6. Surprises

- (o) The bypass carries 0.167 of a layer's output on average, as at 5% (0.149) and 1% (0.181): it does not grow as fewer neurons are kept.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4325. The reference of B1's pairs and of B3 at 8 contexts an update; under-trained, so it decides no comparison (Amendment 1, C).

