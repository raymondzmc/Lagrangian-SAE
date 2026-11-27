---
parent: il06-topk-rcorr-K4312-s42
change: the correction has no bypass from the MLP's input: re-mixing matrix and offset only
baseline: il06-topk-rcorr-K4312-s42
mask_alone: il06-mask-K4312-s42
previous_best: none
---
## Hypothesis

Baseline for the pair without the bypass. B says the bypass is what makes the selection matter little, so removing it should bring the mask's gain back (see il06-joint-remix-K4312-s42).

## Predictions

- validation KL above the baseline's with the bypass (on Qwen2.5-0.5B the bypass carried most of the correction's gain)
- output_share_from_bypass is 0; correction_recon_change_from_start larger than in the baseline
- re-mixing matrix carried by few directions: correction_recon_top8_direction_share above 0.5
