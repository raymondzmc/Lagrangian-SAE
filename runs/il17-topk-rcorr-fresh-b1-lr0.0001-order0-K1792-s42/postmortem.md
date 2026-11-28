# Postmortem: il17-topk-rcorr-fresh-b1-lr0.0001-order0-K1792-s42

Set-up check on Qwen3-1.7B (no new method): the baseline's rate grid at 64 and 128 neurons a layer and the data-order pair, 20,000 fresh contexts (5.1M tokens), 5,000 updates of two half-batches of 2 contexts. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count exact at every token (top-k). No non-finite value; 25 of 139 windows hold a spike (one training batch at twice the mean before it and six standard deviations out) [digest c].
- (o) **Under-trained:** validation_kl changes by -7.2% over the last 20% of tokens.
- (o) Validation 3.4% below training over the last 10% of steps: no memorising on fresh text.

## 2. Timeline

- (o) The re-mixing matrix reaches 90% of its final change at step 2250 (reference: 2450).

## 3. Comparison

- (o) **0.5739 at exactly K against the reference's 0.5480: +4.7% from the data order alone.** On Qwen3-0.6B (8 contexts an update, 40,000 contexts) the same pair differed by 1.4%.

## 4. Predictions

- Within 3% of the reference: **refuted** (+4.7%).
- Half as many contexts an update, so the noise may be larger: **confirmed** (3.4 times Qwen3-0.6B's).

## 5. Where the gap comes from

- (o) After rare tokens (0.627 against 0.544) and on positions 1 to 15 (0.872 against 0.780); after frequent tokens the two orders agree (0.467 against 0.473).

## 6. Surprises

- (o) 25 spike windows against the reference's 13. (i) With 4 contexts an update at 1e-4 the last updates before the end decide part of the final number; the run at 3e-5 has no spike, so its noise may be smaller. Measured next (a second data order at 3e-5).

## 7. Verdict

- **reference.** Test KL 0.5748 against the reference's 0.5475 (+5.0%). The noise line of a single run on this model at 1e-4 is 4.7%, three times Qwen3-0.6B's; the pass rule's 15% on three seeds stays above it, a difference between two rates of 4% does not.

