# Postmortem: il06-topk-pub-reconskip-fresh-b1-K3584-s42

Top-k + trained correction as published (re-mixing, bypass and offset; FVU plus matched KL; Muon and Adam at 1e-4,
no decay) at 128 a layer on Qwen3-0.6B, against the tuned baseline `il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42`.
Sections 1 to 6 written before the test number was read.

## 1. Health (observed, digest c)

Count exactly K. Two spike windows. Not improving at the end: validation KL changes by +0.70% of itself over the last
10% of steps (the tuned baseline still falls 1.85% there). No train-validation gap (-3.0%).

## 2. Timeline

The correction never stops changing; the bypass share rises through the run (0.081 at step 800, 0.128 at the end).

## 3. Comparison with the tuned baseline (observed, digest f of both)

Ahead through the middle (probe KL 0.404 against 0.487 at step 800; 0.344 against 0.387 at step 2700), level at the
end (0.333 against 0.318 on the probe batch). The curves cross in the last half, where the tuned baseline's rate
decays and this run's does not. Re-mixing change 29.9 against 18.0; bypass share 0.128 against 0.064.

## 4. Predictions (hypothesis.md)

- validation KL 1.00 to 1.15 times the tuned baseline's (0.334 to 0.384): **confirmed**: 0.3404, 1.019 times.
- mean per-layer FVU below the tuned baseline's 0.385: **confirmed**: 0.182.
- KL weight settles within 500 steps; training KL still falling at the end: **refuted on the second part**: it
  plateaus (+0.70%).
- Muon trains: **confirmed**.

## 5. Where the gap comes from (inferred)

The plateau at the full rate: the run stops improving in its last tenth while the tuned run, decaying, keeps
improving. As at 64 a layer, the published recipe leads in the middle.

## 6. Surprises

At 64 a layer the same recipe was still falling 7.2% at the end; at 128 it is flat. The larger count fits faster.

## 7. Verdict

Reference. The tuned baseline stays the comparator at 128 a layer (0.3339 against 0.3404). Test KL 0.3373 (tuned
0.3303).
