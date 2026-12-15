---
parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
change: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
mask_alone: none
previous_best: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
---
## Hypothesis

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

The run at 1e-5 collapsed (`il17-topk-distil-fresh-b1-lr1e-05-K3584-s42`): this is the brief's one rerun at 3e-6.

## Predictions

- does not collapse; near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method
