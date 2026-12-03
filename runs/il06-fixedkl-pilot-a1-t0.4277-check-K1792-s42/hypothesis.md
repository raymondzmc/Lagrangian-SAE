---
parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
change: the constraint turned round (step 6): no count target; each kept neuron costs coef per token, coef raised while the running average of the batch KL (momentum 0.95) is under 0.4277 and lowered while over, by 1.25e-5 per nat a step, from 5e-5, never below 0; scored at the gate it trains with
baseline: il06-topk-pub-reconskip-fresh-b1-K1792-s42
mask_alone: none
previous_best: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
---
## Hypothesis

With the KL as the constraint, the frozen form should find on its own the count at which it meets the comparator's
KL; step 2 puts that at 39.5 neurons a layer (1,106 a token) on the three-seed test curve.

## Predictions

- pass (validation KL 0.419 to 0.436 and 35.5 to 43.4 neurons a layer): unlikely on the first attempt. Early in
  training the KL is far above the target (2.8 nats at step 0), so the multiplier sits at 0 and the count rises
  above its start (64 a layer); the multiplier then grows only once the KL falls under the target, late, so the run
  ends with the KL under the target and the count above 43 a layer.
- the multiplier is at 0 for the first 1,000 steps at least
- the count still falling at the end
