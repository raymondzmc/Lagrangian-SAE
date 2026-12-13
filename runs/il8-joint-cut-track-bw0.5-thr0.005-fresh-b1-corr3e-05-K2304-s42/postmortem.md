# Postmortem: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42

The method with its cut-off following the batch, Qwen3-8B, 64 a layer, seed 42. Parent:
`il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42` (cluster). Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**How it was scored.** The machine reached its deadline at 11:23 UTC on 8 Dec, after the 5,000 steps and before
`final.json` (my mistake: the deadline allowed 20 minutes for a scoring that takes 1.75 hours on this model). The
checkpoint, `metrics.jsonl` and `metrics.parquet` had been fetched. The checkpoint was scored on the second machine
by `scripts/score_checkpoint.py --as-trained`: the run's own test scoring on the same 2,000 test contexts with the
thresholds as trained, **no scale solved** (there was no time for the bisection); the count there is 1.001 K. So
this run has `score.json`, not `final.json`, and its test number is at its own count, not at exactly K. Where both
readings exist they agree to 0.15% or better (0.3596 against 0.3601, 0.4658 against 0.4662, 0.5369 against 0.5370).
Sections 1 to 6 were written from the training log and the probe before the test number was read.

## 1. Health

- Constraint met (observed): count over the last 500 steps 1.001 K (parent 0.79 K); the 50-step mean stays between
  0.988 and 1.009 K from step 1,000 on; on the first 400 validation rows 1.000 K, on the test rows 1.001 K.
- No NaN. 19 of 139 windows with a spike (digest c), as many as the parent (19) and in the range of the cluster arms at this count (16 to 20). Two contexts a batch.
- Still improving at the end: -1.4% on the probe over the last 10% of steps. Under-trained, as every arm here.
- Train against validation: the probe batch (4 contexts) is 10% below the training window; not a held-out gap, the
  probe batch is small.

## 2. Timeline (observed, `metrics.jsonl` and digest e)

- Count 1.66 K at step 10 and 1.29 K at step 20 (the same first batches as the parent, which was at 2.04 and 2.92):
  the correction's first updates still enlarge the activations, and the cut-off now follows within about 50 steps.
  Mean of steps 150 to 200: 0.97 K. No step above 1.5 K after step 20 (highest 1.34 K at step 25).
- Multiplier: peak 1.71 at step 47 (parent 31.8 in the first 1,000 steps), under 1 from step 200.
- Mean threshold 1.01 at step 400, 1.04 at the end (parent 2.57). The thresholds reach 90% of their final movement
  at step 2,300 and move 0.18 of their start (parent 1.57 of it).
- The correction slows before the thresholds: bypass share at 90% by step 700, matrices by step 2,200.

## 3. Comparison (seed 42; `improve_tables.py repair`)

| | Top-k | Tracked cut-off | The method (parent) | This run |
|---|---|---|---|---|
| Test KL (this run as trained at 1.001 K; the others at exactly K) | 0.7162 | 0.6815 | 0.7088 | 0.6329 |
| First 400 validation rows, every arm as trained | 0.7141 | 0.6805 | 0.7436 (at 0.78 K) | 0.6362 |
| Probe batch, KL at exactly K, final step | 0.6439 | 0.6088 | 0.6442 | 0.5765 |
| Training KL, last 500 updates | 0.7271 | 0.6917 | 0.7546 | 0.6448 |
| Top-1 agreement, test | 0.6274 | 0.6339 | - | 0.6465 |
| Loss increase, test (nats) | 0.4664 | 0.4349 | - | 0.3864 |

Against top-k -11.6% on test (-10.9% on validation); against the tracked cut-off -7.1% (-6.5%); against the parent
-10.7%. The four readings (test, validation, probe, training loss) agree on the order and roughly on the sizes.

## 4. Predictions

1. Count within 10% of K by step 200, never above 2 K after step 20: **confirmed** (0.97; highest 1.34).
2. Multiplier peak under 10: **confirmed** (1.7).
3. Mean threshold at the end between 0.8 and 1.3: **confirmed** (1.04).
4. Count over the last 500 steps within 2% of K: **confirmed** (1.001). Scoring scale within 0.98 to 1.02: **not
   measured** (no scale was solved); the count on validation and test rows as trained is within 0.1% of K, which a
   scale in that range implies.
5. Test KL below the parent's 0.7088 and top-k's 0.7162: **confirmed** (0.6329, at 1.001 K).
6. (Open) more than 2% below the tracked cut-off's 0.6815: **yes**, 7.1% below.

## 5. Where the difference comes from

The split across layers is the method's pattern from the smaller models: 33 to 67 neurons a token in each of the
first 18 layers and 49 to 113 in each of the last 18, rising to 113 in the last two (the tracked cut-off keeps about
64 everywhere). Overlap with top-k 0.551; 84% of kept pairs inside their token's and layer's largest magnitudes
(parent 0.459 and 90%, at 0.78 K).

## 6. Surprises

- The first 20 steps still overshoot (1.66 K at step 10): tracking at 5% a batch lags the correction's first
  updates. It cost nothing visible here; a faster rate in the warm-up was not tried.
- 19 windows with a training spike. The collapsed cluster run (seed 0) began with one; seed 0 was not run here, so
  whether tracking prevents that collapse is not known.

## 7. Verdict

**Keep.** H1 is confirmed at 64 a layer: with the cut-off following the batch the count holds, and the thresholds'
gain over the untrained cut-off returns (7.1% on test, where the unrepaired method was level at its own count). H2
is refuted (the multiplier needed no change). H3 is refuted at this count. One seed, scored as trained.
