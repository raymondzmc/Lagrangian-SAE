# Postmortem: il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s42

A repeat of [il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42](../il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42/postmortem.md) with an identical config, run so that its trained weights are kept (`checkpoint.pt`). Nothing was chosen from it; sections 1, 2, 5 and 6 are the first run's.

## 3. Comparison

- (o) Validation KL at K 0.360506 against the first run's 0.360506; test KL 0.357332 against 0.357332. Identical to the digits stored.

## 4. Predictions

- Within 1% (Qwen3-0.6B) or 5% (Qwen3-1.7B) of the first run: **confirmed**.

## 7. Verdict

- **reference.** The checkpoint stands for the first run in every model-based evaluation.
