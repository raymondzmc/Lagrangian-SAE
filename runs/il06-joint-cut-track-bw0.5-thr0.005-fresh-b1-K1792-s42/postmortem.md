# Postmortem: il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-K1792-s42

The method with its cut-off following the batch, Qwen3-0.6B, 64 a layer, seed 42. Parent:
`il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42`. Plan: `plans/archive/2026-12-07-count-control-8b.md`. Validation and
test were printed together by the table script; nothing was chosen on either.

## 1. Health

- Constraint met (observed, digest c): count 1,786 at the last step against 1,792; over the last 500 steps 1.00 K;
  scoring scale 1.003 (`improve_tables.py repair`).
- No NaN; 4 of 139 windows with a spike (parent: 6).
- Still improving at the end: the probe KL falls 2.0% over the last 10% of steps (parent 3.5%). Under-trained, like
  every arm at this budget.
- Train against validation: -1.0%.

## 2. Timeline

- Count: 2,330 at step 10, 1,900 at step 40, 1,780 at step 60 (digest f). The highest 50-step mean in the first
  1,000 steps is 1.09 K (parent 1.32 K). The multiplier peaks at 0.6 (parent 3.2).
- Selection at 90% of its final movement at step 2,650 (parent: 950). The thresholds move later and less: 0.239 of
  their start at the end against 0.329, and their mean ends at 0.98 against 1.26 (observed). Inferred: in the
  parent about a quarter of the thresholds' movement was the common rise that offsets the larger activations, made
  early; here the cut-off takes that and what is left is the learning of departures.

## 3. Comparison (seed 42, `improve_tables.py repair`)

| | Top-k | Tracked cut-off | The method | This run |
|---|---|---|---|---|
| Validation KL at K | 0.4304 | 0.3982 | 0.3605 | 0.3652 |
| Test KL at K | 0.4282 | 0.3964 | 0.3573 | 0.3601 |

Against the method +1.3% (validation) and +0.8% (test); against top-k -15.2% and -15.9%; against the tracked cut-off
-8.3% and -9.2%. Top-1 agreement 0.6903 (method 0.6912), loss increase 0.1645 (0.1634).

## 4. Predictions

1. Peak count under 1.25 K: **confirmed** (1.09).
2. Multiplier peak under 3.2: **confirmed** (0.6).
3. Mean threshold at the end between 0.9 and 1.15: **confirmed** (0.98).
4. Validation KL not more than 1.4% above 0.3605: **confirmed, at the edge** (+1.3%).
5. Count within 2% of K over the last 500 steps, scale within 0.98 to 1.02: **confirmed** (1.00; 1.003).

## 5. Where the difference comes from

The split across layers is the method's: 33 to 55 neurons a token in each of the first 16 layers and 73 to 123 in
each of the last 12 (method: 31 to 52 and 66 to 136). Overlap with top-k 0.558 (0.532).

## 6. Surprises

None of size. The half-batch sign agreement of the thresholds' gradient is at chance at the end, as in the parent.

## 7. Verdict

**Keep as a candidate.** On Qwen3-0.6B tracking costs at most the data-order noise (1.3% against a 1.4% line, one
seed) and leaves the lead over both baselines in place. It is not shown to be free: three seeds would be needed to
tell +1.3% from zero.
