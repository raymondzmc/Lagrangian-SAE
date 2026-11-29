# Postmortem: il06-topk-alone-K1792-s42

Amendment 2, E: the reference without a trained correction, Qwen3-0.6B, 64 a layer, seed 42, 40,000 fresh contexts. Top-k alone: nothing trained, scored only, so sections 1, 2, 5 and 6 have nothing to report.

## 3. Comparison

- (o) **2.6285 at exactly K on validation**; the frozen form without the correction 0.9571, the earlier mask alone 0.9923; top-k with the correction 0.4304.

## 4. Predictions

- Far above every trained arm: **confirmed**.

## 7. Verdict

- **reference.** Test KL 2.6327.
