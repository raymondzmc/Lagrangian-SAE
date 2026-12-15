---
parent: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
change: the bands follow the batch (mask.track 0.05), so the correction trains at the count it is scored at
baseline: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
mask_alone: il8-band-alone-K9216-s42
previous_best: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K9216-s42
---
## Hypothesis

Untracked, the band mask with the trained correction kept 1.2 to 6.2 times its budget while training (most on Qwen3-8B), the drift the first cut-off baseline had; its correction was then scored at a count it never trained at. Tracking removes that handicap. Added 15 Dec after a settings audit, as a fairness fix to a baseline, not a tuning of it.

## Predictions

- Test KL at exactly K is below the untracked run's, by more on the larger models (most where the untracked count was furthest from K).
- Still above this model's top-k + trained correction and above the method at every budget.
- The count as trained ends within 2% of K.
