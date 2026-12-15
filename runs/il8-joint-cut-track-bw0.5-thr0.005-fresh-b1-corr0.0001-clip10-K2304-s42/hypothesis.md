---
parent: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s42
change: the correction's rate, 1e-4 in place of 3e-5
baseline: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
mask_alone: none
previous_best: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s42
---
## Hypothesis

Qwen3-8B's one rate (3e-5) was carried from Qwen3-1.7B and never searched on this model. This is one of six runs (three arms at 1e-5 and 1e-4, seed 42, 64 a layer) that check whether any arm's reported run is held back by its rate. Added 15 Dec after a settings audit.

## Predictions

- No arm is more than 3% better on validation KL at this rate than at 3e-5.
- With each arm at its own best of the three rates, the method stays below top-k + trained correction by at least 8% (10.9% at 3e-5).
- At 1e-4 a run may be unstable even with the gradient norm clipped at 10; that is reported as it falls.
