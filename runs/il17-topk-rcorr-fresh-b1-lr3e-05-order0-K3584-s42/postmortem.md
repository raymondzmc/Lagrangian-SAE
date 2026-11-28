# Postmortem: il17-topk-rcorr-fresh-b1-lr3e-05-order0-K3584-s42

Set-up check on Qwen3-1.7B, the extension of top-k's rate grid (no new method): 20,000 fresh contexts, 5,000 updates of two half-batches of 2 contexts. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact at every token. No non-finite value; 6 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -2.5% over the last 20% of tokens.
- (o) Validation 3.2% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; nothing to order.

## 3. Comparison

- (o) **0.4209 at exactly K with data order 0 at 3e-5 (128 a layer) against 0.4049 with order 42: +4.0% from the data order alone.** At 1e-4 and 64 a layer the same pair differed by 4.7%.

## 4. Predictions

- Within 2% of the reference: **refuted** (+4.0%).
- No spike windows: **refuted** (6 of 139).
- Both orders at 3e-5 stay below the run at 1e-4 (0.4363): **confirmed** (0.4049 and 0.4209).

## 5. Where the gap comes from

- (o) Not broken down: a baseline set-up run.

## 6. Surprises

- (o) At 128 a layer the data order moves the run at 3e-5 by 4.0%, as much as at 1e-4 and 64: the noise on this model is not only the rate's spikes.

## 7. Verdict

- **baseline.** Test KL 0.4168 (order 42: 0.4063). 3e-5 is top-k's rate at 128 a layer on this model (mean of two orders 0.4129, against 0.4363 at 1e-4 and 0.4507 at 1e-5); this run is also its seed 0.
