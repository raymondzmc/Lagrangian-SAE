# Postmortem: il17-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42

The method with its cut-off following the batch, Qwen3-1.7B, 64 a layer, seed 42. Parent:
`il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42`. Plan: `plans/archive/2026-12-07-count-control-8b.md`.
Validation and test were printed together by the table script; nothing was chosen on either.

## 1. Health

- Constraint: the last step's probe count is 1,763 against 1,792 (-1.6%, digest c; the parent's is -1.7%); over the
  last 500 training steps the count is 1.00 K and the scoring scale is 1.001.
- No NaN, no spike in 139 windows.
- Still improving at the end: -1.9% over the last 10% of steps (parent -3.5%). Under-trained.
- Train against validation: -5.5% (parent -7.0%).

## 2. Timeline

- The highest 50-step mean count in the first 1,000 steps is 1.10 K (parent 1.73 K); the multiplier peaks at 0.9
  (parent 8.6); the mean threshold ends at 0.99 (parent 1.37). Observed, `improve_tables.py repair`.
- The thresholds have moved 0.184 of their start at the end (parent 0.395).

## 3. Comparison (seed 42)

| | Top-k | Tracked cut-off | The method | This run |
|---|---|---|---|---|
| Validation KL at K | 0.5480 | 0.5205 | 0.4727 | 0.4655 |
| Test KL at K | 0.5475 | 0.5191 | 0.4726 | 0.4662 |

Against the method -1.5% (validation) and -1.4% (test); against top-k -15.0% and -14.8%; against the tracked cut-off
-10.6% and -10.2%. Top-1 agreement 0.6806 (method 0.6774), loss increase 0.2108 (0.2130).

## 4. Predictions

1. Peak count under 1.4 K: **confirmed** (1.10).
2. Multiplier peak under 5: **confirmed** (0.9).
3. Mean threshold at the end between 0.9 and 1.2: **confirmed** (0.99).
4. Validation KL not more than 4.7% above 0.4727: **confirmed** (1.5% below).
5. Count within 2% of K, scale within 0.98 to 1.02: **confirmed** (1.00; 1.001).

## 5. Where the difference comes from

Split across layers as the method's: 35 to 57 a token in the first 16 layers, 70 to 105 in the last 12 (method: 34
to 56 and 65 to 118). Overlap with top-k 0.563 (0.560).

## 6. Surprises

The run is slightly better than its parent where the drift it removes is larger than on Qwen3-0.6B. One seed, and
1.5% is inside this model's data-order noise (4.7%), so it is not a gain; it fits H1's direction.

## 7. Verdict

**Keep as a candidate.** No cost on Qwen3-1.7B on this seed. With Qwen3-0.6B (+1.3%), the two small models say
tracking is neutral within noise where the method already works.
