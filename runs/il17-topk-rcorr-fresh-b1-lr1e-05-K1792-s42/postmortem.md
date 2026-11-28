# Postmortem: il17-topk-rcorr-fresh-b1-lr1e-05-K1792-s42

Set-up check on Qwen3-1.7B, the extension of top-k's rate grid (no new method): 20,000 fresh contexts, 5,000 updates of two half-batches of 2 contexts. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact at every token. No non-finite value; 0 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -3.3% over the last 20% of tokens.
- (o) Validation 5.4% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; nothing to order.

## 3. Comparison

- (o) **0.6523 at exactly K at 1e-5 (64 a layer): +14.7% against 3e-5 (0.5689) and +19.0% against 1e-4 (0.5480).** The grid is bracketed from below at this count.

## 4. Predictions

- Above both 3e-5 and 1e-4: **confirmed**.
- No spike windows: **confirmed** (0).
- Still improving, more steeply than 3e-5: **confirmed** (-3.3% over the last 20% of tokens).

## 5. Where the gap comes from

- (o) Not broken down: a baseline set-up run.

## 6. Surprises

- (o) At 1e-5 the correction moves too slowly for 5.1M tokens: the bypass carries half to three quarters of what it carries at 3e-5.

## 7. Verdict

- **reference.** Test KL 0.6469. Not top-k's rate at this count.
