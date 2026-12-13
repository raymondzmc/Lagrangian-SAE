# Postmortem: il14-cutoff-track-rcorr-fresh-b1-lr3e-05-K5120-s42 (stopped at step 746)

The tracked cut-off baseline on Qwen3-14B, 128 a layer, seed 42, the correction at 3e-5. Stopped by hand at step 746
of 5,000 on 9 Dec, 00:56 UTC, after it had passed the steps where the method's run at this rate left 0.9 nats for
5.5; no `final.json`, no digest; `metrics.jsonl` and `metrics.parquet` are kept. Plan:
`plans/archive/2026-12-08-large-models.md`.

## 1 to 3. What was seen (training KL on fresh batches)

- Fit: peak 71.1 GiB on an 80 GB card in its 30-update check; 2.12 s an update.
- Count 1.01 K over steps 100 to 580 (the tracking holds it).
- Steps 100 to 580: mean 0.78 nats, highest step 1.24. Steps 600 to 620: gradient norm 32 (5 before), highest step
  5.85 nats; 3 steps above 3 nats; mean 2.1 at steps 620 to 640; last step above 2 nats 704; mean 1.05 at steps
  680 to 700.

## 4. Predictions

1. Fit under 78 GB: **confirmed** (71.1 GiB). 2 and 3: not measured to the end.

## 7. Verdict

**Stopped with its pair.** The event at step 600 is the rate's (both arms, same step), though this arm came through
it in 100 updates where the method took 250. Every arm on Qwen3-14B goes to 2e-5. Next:
`il14-cutoff-track-rcorr-fresh-b1-lr2e-05-K5120-s42`.
