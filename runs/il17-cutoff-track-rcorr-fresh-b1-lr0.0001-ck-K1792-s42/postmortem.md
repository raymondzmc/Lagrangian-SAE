# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-ck-K1792-s42

A repeat of [il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42](../il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42/postmortem.md) with an identical config, run so that its trained weights are kept (`checkpoint.pt`). Nothing was chosen from it; sections 1, 2, 5 and 6 are the first run's.

## 3. Comparison

- (o) Validation KL at K 0.520504 against the first run's 0.520504; test KL 0.519131 against 0.519131. Identical to the digits stored.

## 4. Predictions

- Within 1% (Qwen3-0.6B) or 5% (Qwen3-1.7B) of the first run: **confirmed**.

## 7. Verdict

- **reference.** The checkpoint stands for the first run in every model-based evaluation.
