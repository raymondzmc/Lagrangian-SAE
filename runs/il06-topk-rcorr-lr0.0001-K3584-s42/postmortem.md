# Postmortem: il06-topk-rcorr-lr0.0001-K3584-s42

A set-up check of Amendment 1, part B. B1 asks for the difference in validation and in test KL, so this run's test KL was read together with its validation KL; sections 1 to 6 use validation and probe numbers only. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact. No non-finite value.
- (o) **Under-trained:** validation_kl falls by about 2.6% over the last 10% of steps.

## 2. Timeline

- (o) Re-mixing matrix at 90% of its change at step 2,250 [digest e].

## 3. Comparison

- (o) **0.336 at exactly K (128 a layer). The correction with no neuron kept is at 1.56: 4.6 times higher.**

## 4. Predictions

- Far below 1.56: **confirmed**.
- The rate 1e-4 is not tuned at this count: stands.

## 5. Where the gap comes from

- (o) By position and token the profile is the 64-a-layer baseline's, lower throughout.

## 6. Surprises

- (o) The bypass carries 0.15 to 0.18 of a layer's output at every count from 32 to 256.

## 7. Verdict

- **reference.** Test KL 0.3341. B6: at 128 a layer the kept neurons carry the result; the bypass lead stays closed.

