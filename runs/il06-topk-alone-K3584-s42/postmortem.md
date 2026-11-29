# Postmortem: il06-topk-alone-K3584-s42

Amendment 2, E: the reference without a trained correction, Qwen3-0.6B, 128 a layer, seed 42, 40,000 fresh contexts. Top-k alone: nothing trained, scored only, so sections 1, 2, 5 and 6 have nothing to report.

## 3. Comparison

- (o) **1.5007 at exactly K on validation**; the frozen form without the correction 0.6451, the earlier mask alone 0.6810; top-k with the correction 0.3339.

## 4. Predictions

- Far above every trained arm: **confirmed**.

## 7. Verdict

- **reference.** Test KL 1.4917.
