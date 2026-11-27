# Postmortem: il06-joint-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count 0.7% under K (4283), within 1% of K only from step 4450 [digest c, e].
- (o) No non-finite value; 12 of 139 spike windows, one batch at 3.83 nats at step 1000 [digest c, e].
- (o) **Under-trained:** validation_kl falls by 2.51% over the last 10% of steps, the same slope as the baseline [digest c of both].
- (o) Validation 2.5% below training [digest c].

## 2. Timeline

- (o) Order: bypass share at 90% (step 1050), thresholds at 90% of their movement (1550), re-mixing matrix (2000), bypass matrix (2100) [digest e].
- (o) The thresholds do not stop before the correction: they finish 450 steps before the re-mixing matrix does, and move as far as in the mask-alone run (1.08 against 1.15 of their starting size) [digest f, review table].
- (o) The multiplier falls from 2.2 at step 60 to 0.10 at the end [digest f].

## 3. Comparison

- (o) 0.297 at exactly K against the baseline's 0.309: **4.0% lower** [digest d].
- (o) On the probe batch the two runs are level at step 1450 (0.435 both) and at step 5000 (0.289 against 0.294); this run is ahead between steps 420 and 800 (0.443 against 0.508, 0.392 against 0.463) [digest f of both]. The early lead does not survive the baseline's late improvement.
- (o) By layer the two differ most in layers 1 to 9, where this run keeps 84 to 105 neurons against 154 [digest g].

## 4. Predictions

- A, thresholds reach 90% before the re-mixing matrix and end under half the mask-alone run's movement, overlap with the reference mask under 0.5: the first and third are observed (1550 before 2000; overlap 0.278), the second is **refuted** (1.08 against 1.15). The thresholds are not starved: they move as far, to a different place.
- A, sign agreement falls towards 0.5 as the correction grows: **not as stated**. It is 0.50 from step 30 on, and it is the same in the mask-alone run, so it is not caused by the correction [logq selection_gradient_half_batch_sign_agreement, both runs].
- D, scale for exactly K differs from 1 by more than 2% and the two KLs differ by more than 2%: **refuted** (scale 0.995; 0.289 and 0.289) [review table, digest d].
- B, bypass share as high as the baseline's: **confirmed** (mean over layers 0.162 against 0.149).
- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.297 against 0.294 at its own count).

## 5. Where the gap comes from

- (o) By layer: counts 84 to 271; layer 1 keeps 94 neurons and alone costs 0.383 nats, 7.9 times the median layer [digest g, h]. The single-layer KLs sum to 1.90 against the baseline's 0.90, while the whole-model KL is lower: the layers lean on each other more (i).
- (o) By position: worse than the baseline on positions 1 to 15 (0.447 against 0.422), better on 64 to 127 (0.278 against 0.305) [logq, step 5000].
- (o) By token: level after frequent tokens (0.264 against 0.260), better after rare ones (0.312 against 0.325) [logq, step 5000].

## 6. Surprises

- (o) **The kept set moves towards top-k during training.** Overlap with top-k goes from 0.29 at step 0 to 0.50 at the end, and the share of kept neurons inside the top c of their token and layer from 0.645 (step 100 of the check run) to 0.758 [digest f, review table]. In the mask-alone run that share stays at 0.63 to 0.66. Explanation F in the round log comes from this.
- (o) Its kept set is not the mask-alone run's: overlap 0.25 at step 70 and 0.28 at the end [logq kept_overlap_with_reference_mask].
- (o) The count varies by 701 neurons (standard deviation) from token to token around 4312 [logq active_count_spread_over_tokens, step 5000].

## 7. Verdict

- **reference.** Test KL 0.2952, as on 26 Nov: 3.8% below the baseline on this seed. The arm under diagnosis. A, B and D are refuted for it; its kept set moving towards top-k is what round 2 follows up.
