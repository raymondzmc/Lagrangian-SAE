---
parent: il17-topk-pub-recon-fresh-b1-K1792-s42
change: seed 0 (data order 0) in place of 42; the published recipe in the form that did better on seed 42
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-order0-K1792-s42
mask_alone: none
previous_best: il17-topk-pub-recon-fresh-b1-K1792-s42
---
## Hypothesis

On seed 42 this published form was +7.8% against tuned top-k on validation (0.5910 against 0.5480).
Run so that the step 4 comparison has three seeds.

## Predictions

- validation KL against this seed's tuned top-k (0.5739) within the one-seed noise line of seed 42's difference
  (+7.8%), i.e. the same reading: worse
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end
