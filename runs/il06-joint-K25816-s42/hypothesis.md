---
parent: nq06-M-dual+rcorr-joint-K25816-s42
change: the joint arm of 26 Nov run again with the probe on; nothing else changes
baseline: il06-topk-rcorr-K25816-s42
mask_alone: il06-mask-K25816-s42
previous_best: nq06-M-dual+rcorr-joint-K25816-s42
---
## Hypothesis

The arm under diagnosis at 30%. Explanation A: the correction, with 680 times more trained numbers, fits first and leaves the thresholds little to learn, so they stop near where they started. Explanation D: the count is held only on average and the scale solved at scoring disturbs a correction trained at another scale.

## Predictions

- A: selection_movement_from_start reaches 90% of its final value before the re-mixing matrix does, and ends under half of the mask-alone run's; kept_overlap_with_reference_mask stays under 0.5. If the thresholds move as far as in the mask-alone run, A is refuted
- A: selection_gradient_half_batch_sign_agreement falls towards 0.5 as the correction grows
- D: gate_scale_for_exactly_k differs from 1 by more than 2% at the end and validation_kl_at_exactly_k differs from validation_kl by more than 2%. If both are within 2%, D is refuted
- B: output_share_from_bypass is as high as in the baseline
- validation KL at exactly K within 2% of the run of 26 Nov
