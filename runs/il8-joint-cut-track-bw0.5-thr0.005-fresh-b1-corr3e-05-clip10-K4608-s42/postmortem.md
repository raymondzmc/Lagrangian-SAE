# Postmortem: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42

The method with its cut-off tracked on Qwen3-8B, 128 a layer, seed 42, 20,000 contexts, in the stable recipe (clip
at 10, the frozen model in half precision, fused Adam, the lean probe, sliced gradients; the correction at 3e-5).
Rented A100 80 GB, commit 0909de8, clean tree, the pinned token file. Its comparator,
`il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42`, finished training and was lost before scoring (its
postmortem), so the comparison in the same recipe is on the training KL only. Plan:
`plans/archive/2026-12-08-large-models.md`. Sections 1 to 6 were written from the training logs and the digest.

## 1. Health

- Fit and speed: peak 45.7 GiB; 2.74 hours of training (1.97 s an update, the probe's 0.57 h included), against
  7.25 hours for the same arm in the first recipe on the same kind of card.
- Count (observed): 1.00 K over the last 500 steps; scoring scale 0.999; the highest 50-step mean in the first
  1,000 steps is 1.22 K; multiplier peak 1.4, 0.10 at the end; mean threshold 1.03.
- No NaN. 11 of 139 windows with a spike (single batches at 1.9 to 2.2 nats at steps 1,900, 2,150 and 2,500); no
  50-step window above 0.90 nats after step 100 (the first recipe's run of this arm: 1.55). 1.3% of updates after
  step 100 were clipped; the largest gradient norm before the clip was 519 (step 274), the median 3.9.
- Not improving on the probe at the end (+0.01% over the last 10% of steps); the training KL still falls (0.565,
  then 0.550 over the last two 500-step windows).

## 2. Timeline

- The bypass share is at 90% of its final value by step 1,250, the correction's matrices by step 2,100, the
  thresholds by step 2,200 (they move 0.169 of their start).
- Against the first recipe's run of this arm, the training KL is higher over steps 100 to 500 (0.873 and 0.855
  against 0.757 and 0.723 over steps 100 to 250 and 250 to 500), lower over steps 500 to 2,000, where that run went
  through its excursion (0.800, 0.773, 0.750 against 0.815, 0.931, 0.781), and equal from step 2,000 (0.693, 0.603,
  0.557 against 0.686, 0.602, 0.558 over steps 2,000 to 3,000, 3,000 to 4,000 and 4,000 to 5,000).
- Against the stable recipe's cut-off, the training KL is lower in every 500-step window from step 500: 0.800
  against 0.856, 0.773 against 0.843, 0.750 against 0.799, 0.711 against 0.752, 0.674 against 0.707, 0.619 against
  0.649, 0.586 against 0.620, 0.565 against 0.598, 0.550 against 0.580.

## 3. Comparison (seed 42, 128 a layer)

| | First recipe | Stable recipe |
|---|---|---|
| The method, cut-off tracked: validation KL at exactly K | 0.5387 | 0.5419 |
| The method: test KL at exactly K | 0.5370 | 0.5390 |
| The method: training KL, last 500 updates | 0.5472 | 0.5499 |
| Tracked cut-off: test KL at exactly K | 0.5505 | lost before scoring |
| Tracked cut-off: training KL, last 500 updates | 0.5644 | 0.5800 |
| Top-k: test KL at exactly K | 0.6150 (through an excursion of 3.9 nats) | not run |

Top-1 agreement 0.6743 and loss increase 0.3100 nats on test (first recipe: 0.6722 and 0.3059). The model's own
test loss is 2.8986 in half precision and 2.8976 in single.

## 4. Predictions

1. No 50-step window above 2 nats after step 100: **confirmed** (0.90).
2. Count (last 500 steps within 2% of K, scale 0.98 to 1.02, multiplier peak under 5): **confirmed** (1.00; 0.999;
   1.4).
3. Peak memory under 50 GB and under 2 s an update: **confirmed** (45.7 GiB; 1.97 s with the probe, 1.56 without).
4. Test KL within 3% of the first recipe's 0.5370: **confirmed** (0.5390, +0.4%).
5. Test KL below the stable recipe's cut-off on this seed: **not measured** (that run has no test score). On the
   training KL of the last 500 updates the method is 5.2% lower (0.5499 against 0.5800). On Qwen3-14B at this count
   the same quantity matched the test difference (8.4% both).

## 5. Where the difference comes from

The split across layers: 61 to 116 neurons a token in each of the first 18 layers, 112 to 205 in each of the last
18 (the cut-off keeps 128 everywhere). Overlap with top-k's kept set 0.576.

## 6. Surprises

- The stable recipe changes the method's result by 0.4% and the cut-off's training KL by 2.8% (0.5800 against
  0.5644), on one run each. Both arms train more slowly over steps 100 to 500 in the stable recipe; the method
  catches up by step 2,000 and the cut-off does not. The cut-off's three seeds in the first recipe span 0.5505 to
  0.5641 on test (2.5%), so one run does not separate a recipe effect from run-to-run spread. If it is a recipe
  effect, the stable recipe understates the baseline: against the better of the cut-off's two recipes the method's
  margin on this seed is 2.1% to 2.5%, against the stable one about 5%.
- 34% to 38% of the first 100 updates (the warm-up) have a gradient norm above 10 in every arm and both recipes, so
  the clip acts on a third of the warm-up and on 1% to 2% of the updates after it.

## 7. Verdict

**Keep.** In the stable recipe the method holds its count on Qwen3-8B, trains 2.65 times faster than in the first
recipe and scores the same (0.5390 against 0.5370). The like-for-like comparison with the cut-off has no test
number; on the training KL the method is 5.2% lower. Next: the cluster's three seeds of all three arms, and the
cut-off in both recipes read side by side (surprise 1).
