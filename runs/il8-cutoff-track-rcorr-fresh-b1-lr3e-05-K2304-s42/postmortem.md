# Postmortem: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K2304-s42

Qwen3-8B (36 layers of 12,288 neurons), 64 neurons a layer, seed 42; run by the co-author on the cluster
(`scripts/cluster/start_here.sh`, commit 3864c4c, NVIDIA A100-SXM4-80GB, 7.0 h). Every arm's correction at
3e-5, not tuned on this model; 20,000 contexts at 4 an update. **No hypothesis was written before the cluster runs**, so
there are no predictions to score. Written 7 Dec from the digest and metrics.jsonl; sections 1 to 6 use validation
numbers only.

## 1. Health (observed, digest c)

- reached the count: yes (active_count 2281 against K 2304, -1.0%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.10% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.623 against train_kl_window_mean 0.692 over the last 10% of steps (-9.9%)

## 2. Timeline

Nothing to train in the selection (the cut-off follows the batch); the correction trains throughout.

## 3. Comparison (observed)

Validation KL at K 0.6858, against top-k's 0.7191 (-4.6%). Count over the last 500 steps 1.001 of K.

## 4. Predictions

None recorded before the run.

## 5. Where the gap comes from

The count free to vary by token, as on the smaller models (5% to 9% there).

## 6. Surprises

None.

## 7. Verdict

Reference. Test KL 0.6815 (top-k 0.7162, -4.8%).
