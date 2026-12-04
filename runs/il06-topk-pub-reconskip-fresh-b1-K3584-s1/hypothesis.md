---
parent: il06-topk-pub-reconskip-fresh-b1-K3584-s42
change: seed 1 (data order 1) in place of 42; the published recipe in the form that did better on seed 42
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s1
mask_alone: none
previous_best: il06-topk-pub-reconskip-fresh-b1-K3584-s42
---
## Hypothesis

On seed 42 this published form was +1.9% against tuned top-k on validation (0.3404 against 0.3339).
Run so that the step 4 comparison has three seeds.

## Predictions

- validation KL against this seed's tuned top-k (0.3302) within the one-seed noise line of seed 42's difference
  (+1.9%), i.e. the same reading: level
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end
