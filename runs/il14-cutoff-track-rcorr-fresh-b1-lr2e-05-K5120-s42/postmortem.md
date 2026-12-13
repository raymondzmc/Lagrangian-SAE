# Postmortem: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-K5120-s42 (stopped at step 860)

The tracked cut-off baseline on Qwen3-14B, 128 a layer, seed 42, the correction at 2e-5, no gradient clipping.
Stopped by hand at step 860 of 5,000 on 9 Dec, 02:14 UTC, to be run again with its pair under a clip; no
`final.json`, no digest; `metrics.jsonl` and `metrics.parquet` are kept. Plan: `plans/archive/2026-12-08-large-models.md`.

## What was seen (training KL on fresh batches)

- Count 1.00 to 1.02 K throughout (the tracking holds it).
- Steps 100 to 860: mean 0.76 nats, highest step 2.97. No step above 3 nats.
- Gradient norm: median 4.9. Updates above 25: steps 158, 166, 613, 655, 671, 678 (28 to 43), then 835 (65),
  839 (85), 843, 844 (31, 38), **857 (1,483) and 859 (713)**, with the KL at 1.1 and 2.4 nats at those two.

## Reading

The method's unclipped run broke at steps 807 and 840 of this data order; this arm passed those with ordinary
losses, but met gradients of 65 and 85 at steps 835 and 839 and of 1,483 and 713 at steps 857 and 859, the largest
seen on any model. It was stopped one step later, so whether it would have broken as the method did is not known
(inferred: likely, its KL was rising). The outliers of this stretch of the data order are therefore both arms',
not the method's alone, though the method was hit first.

## Verdict

**Stopped with its pair.** Next: `il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42`.
