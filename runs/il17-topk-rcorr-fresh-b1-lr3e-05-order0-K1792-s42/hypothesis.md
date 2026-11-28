---
parent: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
change: the data order is 0 in place of 42; the seed stays 42 (64 neurons a layer; the correction at 3e-05)
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

The paired noise on Qwen3-1.7B at the rate without spikes. At 1e-4 and 64 a layer the data order moved the run by 4.7% (0.5480 and 0.5739), with 13 and 25 spike windows; at 3e-5 there was none, so the noise should be smaller there. No new method. At 64 the two orders at each rate also decide the baseline's rate: the mean at 1e-4 is 0.5610.

## Predictions

- within 2% of the reference (0.5689): less than half the noise at 1e-4
- no spike windows
- the mean of the two orders at 3e-5 is within 2.4% of the mean at 1e-4 (0.5610): the two rates are not distinguishable at 64, and the lower mean is taken

Nothing in this arm draws random numbers, so this run is also the baseline's seed 0 at this rate (seed and data order were one number in every run on Qwen3-0.6B).
