# Postmortem: il17-topk-rcorr-fresh-b8-lr3e-05-K3584-s42

Top-k with the trained correction at 160,000 fresh contexts, 128 a layer, seed 42, Qwen3-1.7B, at 3e-5: the matched-token baseline of the frozen form's long run. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed.

## 1. Health

- (o) Count exact. No non-finite value; 76 of 839 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -1.9% over the last 10% of steps.
- (o) Validation 5.3% below training.

## 2. Timeline

- (o) Only the correction trains.

## 3. Comparison

- (o) **0.3119 at exactly K**, -23.0% against its 20,000-context run (0.4049).

## 4. Predictions

- Far below its 20,000-context value: **confirmed** (-23.0%).
- Still improving at the end: **confirmed**.

## 5. Where the gap comes from

- (o) Not broken down: a baseline run.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL 0.3137.
