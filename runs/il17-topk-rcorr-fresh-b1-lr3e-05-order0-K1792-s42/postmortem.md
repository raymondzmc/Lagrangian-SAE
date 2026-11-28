# Postmortem: il17-topk-rcorr-fresh-b1-lr3e-05-order0-K1792-s42

Set-up check on Qwen3-1.7B, the extension of top-k's rate grid (no new method): 20,000 fresh contexts, 5,000 updates of two half-batches of 2 contexts. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact at every token. No non-finite value; 3 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -0.6% over the last 20% of tokens.
- (o) Validation 5.6% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; nothing to order.

## 3. Comparison

- (o) **0.5630 at exactly K with data order 0 at 3e-5 (64 a layer) against 0.5689 with order 42: -1.0% from the data order alone.** At 1e-4 and 64 a layer the same pair differed by 4.7%.

## 4. Predictions

- Within 2% of the reference: **confirmed** (-1.0%).
- No spike windows: **refuted** (3 of 139).
- The mean of the two orders at 3e-5 (0.5660) is within 2.4% of the mean at 1e-4 (0.5610): **confirmed**; the lower mean is 1e-4's.

## 5. Where the gap comes from

- (o) Not broken down: a baseline set-up run.

## 6. Surprises

- (o) At 64 a layer the data-order noise at 3e-5 is a fifth of that at 1e-4.

## 7. Verdict

- **reference.** Test KL 0.5665 (order 42: 0.5698). At 64 a layer the two-order means are 0.5660 at 3e-5 and 0.5610 at 1e-4: not distinguishable; by the rule fixed before these runs top-k's rate at 64 is 1e-4.
