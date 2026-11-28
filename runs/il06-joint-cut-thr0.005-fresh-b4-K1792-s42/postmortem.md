# Postmortem: il06-joint-cut-thr0.005-fresh-b4-K1792-s42

Round 5, explanation L (length): the kept form of round 4 (kernel width 0.2) at 160,000 fresh contexts, 64 a layer, seed 42. Mask arms keep K a token on average over tokens. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) Count -0.2% from K at the end (1789); the multiplier ends at 0.123 [digest c, e].
- (o) No non-finite value; 17 of 439 windows hold a spike.
- (o) **Under-trained:** validation_kl still falls by 3.4% over the last 10% of steps.
- (o) Validation 2.6% below training.

## 2. Timeline

- (o) Thresholds at 90% of their movement at step 3,350 of 20,000, the re-mixing matrix at 8,350: the selection settles first, as at 40,000 contexts [digest e].

## 3. Comparison

- (o) **0.2944 at K on average at 160,000 contexts: -16.1% against top-k with the correction at the same tokens (0.3510), -5.8% against the old joint arm (0.3125).** At 40,000 contexts the same three were 0.3581, 0.4304 and 0.3807: -16.8% and -5.9%.

## 4. Predictions

- 15% or more below the baseline at 160,000 contexts (under 0.2984): **confirmed** (0.2944).
- Below the old joint arm by about the 5.9% seen at 40,000: **confirmed** (-5.8%).
- Lead under 12%, so part of the gain was a faster start: **refuted** (-16.1%).

## 5. Where the gap comes from

- (o) Not broken down further: the lead is the same size as at 40,000 contexts, where it was located (round 4's postmortems).

## 6. Surprises

- (o) The count ends within 0.2% of K here, against 1% to 2% under K in the 40,000-context runs: the one-sided control has time to close.

## 7. Verdict

- **keep.** Test KL 0.2929 at 160,000 contexts: -16.1% against top-k with the correction (0.3491), -5.7% against the old joint arm (0.3105); all three still improving (under-trained). The kept form's lead at 64 a layer does not shrink with four times the text.
