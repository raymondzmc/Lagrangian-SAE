---
parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
change: the data order is 0 in place of 42; the seed stays 42 (128 neurons a layer; the correction at 3e-05)
baseline: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
mask_alone: none
previous_best: none
---
## Hypothesis

The paired noise on Qwen3-1.7B at the rate without spikes. At 1e-4 and 64 a layer the data order moved the run by 4.7% (0.5480 and 0.5739), with 13 and 25 spike windows; at 3e-5 there was none, so the noise should be smaller there. No new method. At 128 this is the noise at the rate that came out best.

## Predictions

- within 2% of the reference (0.4049): less than half the noise at 1e-4
- no spike windows
- both orders at 3e-5 stay below the run at 1e-4 (0.4363)

Nothing in this arm draws random numbers, so this run is also the baseline's seed 0 at this rate (seed and data order were one number in every run on Qwen3-0.6B).
