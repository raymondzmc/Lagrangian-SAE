---
parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
change: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
baseline: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
mask_alone: none
previous_best: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s42
---
## Hypothesis

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

## Predictions

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method
