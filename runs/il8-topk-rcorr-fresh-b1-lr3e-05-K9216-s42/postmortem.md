# Postmortem: il8-topk-rcorr-fresh-b1-lr3e-05-K9216-s42

Qwen3-8B (36 layers of 12,288 neurons), 256 neurons a layer, seed 42; run by the co-author on the cluster
(`scripts/cluster/start_here.sh`, commit 3864c4c, NVIDIA A100-SXM4-80GB, 6.8 h). Every arm's correction at
3e-5, not tuned on this model; 20,000 contexts at 4 an update. **No hypothesis was written before the cluster runs**, so
there are no predictions to score. Written 7 Dec from the digest and metrics.jsonl; sections 1 to 6 use validation
numbers only.

## 1. Health (observed, digest c)

- reached the count: yes (active_count 9216 against K 9216, +0.0%)
- NaN or spike: yes (0 non-finite values, 34 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.42% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.427 against train_kl_window_mean 0.492 over the last 10% of steps (-13.1%)

## 2. Timeline

Nothing to train in the selection; the correction trains throughout.

## 3. Comparison (observed)

Validation KL at K 0.4805. Count over the last 500 steps 1.000 of K.

## 4. Predictions

None recorded before the run.

## 5. Where the gap comes from

The baseline.

## 6. Surprises

None.

## 7. Verdict

Baseline. Test KL 0.4819.
