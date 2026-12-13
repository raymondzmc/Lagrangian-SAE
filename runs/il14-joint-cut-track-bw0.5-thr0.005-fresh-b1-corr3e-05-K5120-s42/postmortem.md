# Postmortem: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K5120-s42 (stopped at step 964)

The method with its cut-off tracked on Qwen3-14B, 128 a layer, seed 42, the correction at 3e-5. Stopped by hand at
step 964 of 5,000 on 9 Dec, 00:45 UTC; no `final.json`, no digest; `metrics.jsonl` (964 steps) and `metrics.parquet`
are kept. Plan: `plans/archive/2026-12-08-large-models.md`. All numbers below are training KL on fresh batches (observed).

## 1. Health

- Fit and speed (from its 30-update check): peak memory 69.2 GiB on an 80 GB card, 2.17 s an update.
- Count: 0.99 K on average over steps 100 to 580, multiplier at most 0.61, mean threshold 1.008. The control holds.
- **Not stable.** Steps 100 to 580: mean 0.82 nats (highest step 1.88). Steps 580 to 600: gradient norm 26 (5.7
  before). Step 605: the first step above 3 nats. Steps 600 to 800: mean 4.8 nats, highest 7.1; 185 steps above 3
  nats. Last step above 2 nats: 840. Steps 800 to 964: mean 1.43.

## 2. Timeline

Gradient norm rises at 580 to 600, then the KL jumps within 20 updates. During the 200 updates at about 5 nats the
count stays between 0.90 and 1.04 K, the multiplier under 0.9 and the mean threshold moves from 1.010 to 1.025. So
the order is: the correction's step first, the mask barely at all. (Inferred: the correction's matrices took a step
that broke the model's output; nothing in the log says which layer.)

## 3. Comparison

The tracked cut-off at the same rate, seed and data order (`il14-cutoff-track-rcorr-fresh-b1-lr3e-05-K5120-s42`,
stopped at step 746) is hit at the same place (gradient norm 32 at steps 600 to 620, first step above 3 nats at
608) and comes back far sooner: 3 steps above 3 nats, last step above 2 nats 704, mean 1.05 at steps 680 to 700.
Before the event the two are level (0.82 against 0.78 over steps 100 to 580).

## 4. Predictions (of its hypothesis.md)

1. Fit under 78 GB: **confirmed** (69.2 GiB).
2. Count: on track at step 964 (highest 50-step mean 1.12 K; multiplier peak 0.88); not measured to the end.
3. "No divergence (window mean under 2 nats after step 1,500)": **not measured as written**; the run was stopped
   before step 1,500. A window mean of 5.5 nats at step 620 to 640 is the event that prediction was about.
4. Test KL: not measured.

## 5. Where it comes from

Rate times width. The correction's rate times the width of its matrices is 0.10 where it was tuned (Qwen3-0.6B at
1e-4), 0.06 and 0.20 for the two rates tried on Qwen3-1.7B (none and 13 to 25 of 139 windows with a spike), 0.12 on
Qwen3-8B at 3e-5 (13 to 26 windows with a spike in every arm, one top-k run at 3.9 nats for 500 updates), and 0.15
here.

## 6. Surprises

The same shock cost the method 200 updates at 5 nats and the untrained cut-off 60 updates at 2. One pair of runs;
whether the method is more fragile under too large a step, or this is chance, is not known.

## 7. Verdict

**Discard the rate, not the form.** 3e-5 is too large a step for the correction on Qwen3-14B. Every arm on this
model goes to 2e-5 (rate times width 0.10), the rate the plan named beforehand for this case. Next:
`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-K5120-s42`.
