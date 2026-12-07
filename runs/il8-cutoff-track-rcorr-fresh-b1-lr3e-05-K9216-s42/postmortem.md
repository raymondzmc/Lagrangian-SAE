# Postmortem: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K9216-s42

Qwen3-8B (36 layers of 12,288 neurons), 256 neurons a layer, seed 42; run by the co-author on the cluster
(`scripts/cluster/start_here.sh`, commit 3864c4c, NVIDIA A100-SXM4-80GB, 7.0 h). Every arm's correction at
3e-5, not tuned on this model; 20,000 contexts at 4 an update. **No hypothesis was written before the cluster runs**, so
there are no predictions to score. Written 7 Dec from the digest and metrics.jsonl; sections 1 to 6 use validation
numbers only.

## 1. Health (observed, digest c)

- reached the count: yes (active_count 9167 against K 9216, -0.5%)
- NaN or spike: yes (0 non-finite values, 29 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.16% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.403 against train_kl_window_mean 0.454 over the last 10% of steps (-11.2%)

## 2. Timeline

Nothing to train in the selection (the cut-off follows the batch); the correction trains throughout.

## 3. Comparison (observed)

Validation KL at K 0.4465, against top-k's 0.4805 (-7.1%). Count over the last 500 steps 1.000 of K.

## 4. Predictions

None recorded before the run.

## 5. Where the gap comes from

The count free to vary by token, as on the smaller models (5% to 9% there).

## 6. Surprises

None.

## 7. Verdict

Reference. Test KL 0.4428 (top-k 0.4819, -8.1%).
