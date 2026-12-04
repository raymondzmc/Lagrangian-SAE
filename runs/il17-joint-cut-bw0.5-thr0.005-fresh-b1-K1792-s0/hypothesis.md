---
parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
change: seed 0 (data order 0) in place of 42, otherwise the method with the correction at 1e-4 on Qwen3-1.7B at 64 a layer, as run on seed 42
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
mask_alone: none
previous_best: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s0
---
## Hypothesis

On seed 42 the method with the correction at 1e-4 probed above top-k at every probe size (k = 5: 0.7506 against 0.7433)
and well above the 3e-5 method (0.7303). If the probing deficit at 64 a layer goes with the slower correction, the same
holds on seeds 0 and 1.

## Predictions

- test KL above the 3e-5 method's on this seed and below top-k's (seed 42: 0.4918 against 0.4726 and 0.5475)
- sparse probing at k = 5 above top-k's on this seed (probing.json of `il17-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s0`)
  and above the 3e-5 method's
