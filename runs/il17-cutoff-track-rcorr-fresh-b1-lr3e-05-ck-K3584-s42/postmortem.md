# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-ck-K3584-s42

A repeat of [il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42](../il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42/postmortem.md) with an identical config, run so that its trained weights are kept (`checkpoint.pt`). Nothing was chosen from it; sections 1, 2, 5 and 6 are the first run's.

## 3. Comparison

- (o) Validation KL at K 0.368377 against the first run's 0.368377; test KL 0.369943 against 0.369943. Identical to the digits stored.

## 4. Predictions

- Within 1% (Qwen3-0.6B) or 5% (Qwen3-1.7B) of the first run: **confirmed**.

## 7. Verdict

- **reference.** The checkpoint stands for the first run in every model-based evaluation.
