# Postmortem: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s0

A repeat of [il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0](../il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0/postmortem.md) with an identical config, run so that its trained weights are kept (`checkpoint.pt`). Nothing was chosen from it; sections 1, 2, 5 and 6 are the first run's.

## 3. Comparison

- (o) Validation KL at K 0.433695 against the first run's 0.433695; test KL 0.432575 against 0.432575. Identical to the digits stored.

## 4. Predictions

- Within 1% (Qwen3-0.6B) or 5% (Qwen3-1.7B) of the first run: **confirmed**.

## 7. Verdict

- **reference.** The checkpoint stands for the first run in every model-based evaluation.
