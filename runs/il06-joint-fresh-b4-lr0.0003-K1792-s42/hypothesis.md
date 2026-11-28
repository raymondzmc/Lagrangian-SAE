---
parent: il06-joint-fresh-b2-lr0.0003-K1792-s42
change: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 4 times 40,000 contexts, each read once; the correction at 0.0003
baseline: il06-topk-rcorr-fresh-b4-lr0.0003-K1792-s42
mask_alone: il06-mask-thr0.1-K1792-s42
previous_best: il06-joint-lr0.0001-K1792-s42
---
## Hypothesis

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

## Predictions

- compare with il06-topk-rcorr-fresh-b4-lr0.0003-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%
