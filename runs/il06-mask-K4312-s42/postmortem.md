# Postmortem: il06-mask-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 1.9% under K at the end (4232) [digest c]; the scale for exactly K is 0.989 [review table].
- (o) No non-finite value, no spike window [digest c].
- (o) **Under-trained, mildly:** validation_kl falls by 1.19% over the last 10% of steps [digest c].
- (o) Validation 1.9% below training [digest c].

## 2. Timeline

- (o) Thresholds at 90% of their final movement at step 1800; the best probe KL is at step 4050, not the end [digest e].
- (o) The kept set never stops changing (0.30 per 100 steps at the end) [digest e].

## 3. Comparison

- (o) 0.611 at exactly K, 98% above the baseline's 0.309 [digest d].
- (o) The curves separate from the first deep point: the baseline is at 0.49 by step 120, this run at 0.64 at step 1450 [digest f of both runs].

## 4. Predictions

- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.611 against 0.612).
- Share of kept neurons inside the top c of their token and layer: **0.655**, under 0.7 [review table]. By the rule written in advance the mask's gain over top-k alone is neuron choice, not only its split across layers. It is 0.633 after 100 steps (the check run) and 0.655 at the end: training does not move the mask towards magnitude ranking when there is no correction.
- Overlap with top-k well under 1 and counts far from uniform: **confirmed** (0.430; 86 to 275 a layer) [review table, digest g].
- Thresholds keep moving past step 1000: **confirmed** (90% at step 1800).

## 5. Where the gap comes from

- (o) By layer: counts 86 to 275 against a uniform 154, most in layers 16 to 21 and 26 [digest g].
- (o) By position and token: 0.691 on positions 1 to 15 against 0.56 to 0.63 after; 0.560 after frequent tokens, 0.636 after rare [logq, step 5000]. The same shape as the baseline at twice the level.

## 6. Surprises

- (o) The thresholds' gradient is noise at half a batch: sign agreement between the two halves of the probe batch is 0.529 at step 0 and 0.500 to 0.504 from step 50 on [logq selection_gradient_half_batch_sign_agreement]. The mask still halves top-k's KL, so the signal is there, but only in the average over many steps (i).
- (o) The count is very uneven over tokens: standard deviation 745 around 4312 [logq active_count_spread_over_tokens, step 5000].

## 7. Verdict

- **reference.** Test KL 0.6071, as on 26 Nov. Reference only. What it shows: with no correction the mask stays far from magnitude ranking and gains by it.
