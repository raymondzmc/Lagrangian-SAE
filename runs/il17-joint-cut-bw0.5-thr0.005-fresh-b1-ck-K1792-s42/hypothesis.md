---
parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
change: none: an exact repeat, run so that its trained weights are kept and it can be probed (the first run was collected without them)
baseline: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
mask_alone: none
previous_best: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
---
## Hypothesis

On Qwen3-1.7B at 64 a layer the method (correction at 3e-5) probed behind top-k (k = 5: 0.7339 against 0.7451, three seeds). The method with the correction at 1e-4 is the brief's frozen rate; if the probing deficit comes from the slower correction, this run probes level with top-k.

## Predictions

- test KL reproduces the first run's 0.4918 to every stored digit (nothing in the arm draws random numbers), as the 33 repeats of 30 Nov did
- sparse probing at k = 5 within 0.008 (one seed's reliable gap) of top-k's seed-42 value (0.7433 at k = 5; the method at 3e-5 gave 0.7303 on that seed), i.e. not behind
