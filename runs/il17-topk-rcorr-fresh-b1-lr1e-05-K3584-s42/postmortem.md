# Postmortem: il17-topk-rcorr-fresh-b1-lr1e-05-K3584-s42

Set-up check on Qwen3-1.7B, the extension of top-k's rate grid (no new method): 20,000 fresh contexts, 5,000 updates of two half-batches of 2 contexts. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact at every token. No non-finite value; 0 of 139 windows hold a spike.
- (o) **Under-trained:** validation_kl changes by -1.3% over the last 20% of tokens.
- (o) Validation 3.0% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; nothing to order.

## 3. Comparison

- (o) **0.4507 at exactly K at 1e-5 (128 a layer): +11.3% against 3e-5 (0.4049) and +3.3% against 1e-4 (0.4363).** The grid is bracketed from below at this count.

## 4. Predictions

- Within 4.7% of 3e-5 or above it: **confirmed** (above, +11.3%); more than 4.7% below, so the grid goes down again: **refuted**.
- No spike windows: **confirmed** (0).
- Still improving, more steeply than 3e-5: **refuted** (-1.3% over the last 20% of tokens).

## 5. Where the gap comes from

- (o) Not broken down: a baseline set-up run.

## 6. Surprises

- (o) At 1e-5 the correction moves too slowly for 5.1M tokens: the bypass carries half to three quarters of what it carries at 3e-5.

## 7. Verdict

- **reference.** Test KL 0.4516. Not top-k's rate at this count.
