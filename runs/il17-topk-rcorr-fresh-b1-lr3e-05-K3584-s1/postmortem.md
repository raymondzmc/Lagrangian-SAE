# Postmortem: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s1

Top-k with the trained correction on Qwen3-1.7B at its chosen rate, 128 a layer, seed 1; 20,000 fresh contexts. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed.

## 1. Health

- (o) Count exact at every token. No non-finite value; 3 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -4.1% over the last 20% of tokens.
- (o) Validation 5.6% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; nothing to order.

## 3. Comparison

- (o) **0.4026 at exactly K.**

## 4. Predictions

- Within 4.7% of the two other seeds (0.4049, 0.4209): **confirmed**.

## 5. Where the gap comes from

- (o) Not broken down: a baseline run.

## 6. Surprises

- (o) Nothing unexpected.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4047.
