# Postmortem: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-K5120-s42 (stopped at step 1,050)

The method with its cut-off tracked on Qwen3-14B, 128 a layer, seed 42, the correction at 2e-5, no gradient clipping.
Stopped by hand at step 1,050 of 5,000 on 9 Dec, 02:08 UTC; no `final.json`, no digest; `metrics.jsonl` and
`metrics.parquet` are kept. Plan: `plans/archive/2026-12-08-large-models.md`. Numbers are training KL on fresh batches.

## 1. Health

- Count: 0.98 to 1.01 K over steps 100 to 800; multiplier under 0.7 after step 100; mean threshold 1.02.
- Steps 100 to 800: window means 0.67 to 0.86 nats, lower than the same steps at 3e-5 until that run broke.
- **Not stable.** Step 807: 8.4 nats (gradient norm 422), back to 1.1 to 2.4 for 30 updates. Step 840: gradient norm
  631 (the median over steps 100 to 800 is 4.9). Step 841: 19.3 nats. Steps 842 to 1,050: 4.5 to 6.5 nats, 212 steps
  above 3 nats, 5.6 over the last 50. Not recovering when stopped.

## 2. Timeline

The order is one update with a gradient 86 to 129 times the median, then the jump on the next update. At step 840
the count of that update is about 5 K (the mean of steps 840 to 845 is 2.2 K): one context of the four with
activations far out of range. After the jump the count is back at 0.75 to 1.0 K and the multiplier under 0.7.

## 3. Comparison

- At 3e-5 the same arm broke at step 605 after a gradient norm of 341 and was recovering by step 880; here, at a
  lower rate, later and for longer. Lowering the rate moved the event and did not remove it.
- The tracked cut-off at 2e-5 without clipping (`il14-cutoff-track-rcorr-fresh-b1-lr2e-05-K5120-s42`) through the
  same updates: see its postmortem.
- The same signature elsewhere (`metrics.jsonl` of each run): Qwen3-8B top-k at 128 a layer, seed 42: gradient norms
  331 and 712 at steps 608 and 613, then 3.9 nats for 500 updates; Qwen3-8B, the method without tracking, seed 0 at
  64 a layer: 658 and 1,803 at steps 395 and 401, then the collapse. Medians there are 5 to 9. Qwen3-0.6B and 1.7B
  have such updates too (88 and 107 against medians of 3.0 and 4.4) and show nothing after them.

## 4. Predictions

1. "No window of 50 steps with a mean KL above 2 nats after step 100": **refuted** (5.6 nats from step 841).
2 to 4: not measured.

## 5. Where it comes from (inferred)

Adam without a clip. A gradient far above a coordinate's history gives a step of about 2 times the rate on every
entry it touches, in one direction, decaying over ten updates: about 20 times the rate in total, against the
fraction of the rate an ordinary update moves an entry. (Corrected on 9 Dec: this first said 3.2 and 30, from
(0.1 g) / sqrt(0.001 g^2), which leaves out the second moment's start-up correction; at steps 400 to 850 a
simulation gives 1.8 to 2.3 and 17 to 23.) That is why lowering the rate moved
the event and did not remove it. Why the two larger models break after such an update and the two smaller do not is
not established: what is observed is that their outliers are larger against their medians (60 to 200 times on
Qwen3-8B and Qwen3-14B, 24 to 29 times on Qwen3-0.6B and 1.7B).

## 6. Surprises

The method's run has spikes the cut-off's does not have at the same updates (step 787: 2.4 nats and a gradient norm
of 50 here, 1.0 and 6 there), so the events are not only the batch's.

## 7. Verdict

**Discard the unclipped recipe on this model.** Every arm on Qwen3-14B takes a clip of the update's gradient norm
at 10 (about twice the median; 97% of updates are under it at 2e-5). Next:
`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42`.
