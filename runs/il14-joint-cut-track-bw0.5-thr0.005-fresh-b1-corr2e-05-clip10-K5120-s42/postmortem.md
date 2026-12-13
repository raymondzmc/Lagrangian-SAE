# Postmortem: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42

The method with its cut-off tracked on Qwen3-14B, 128 a layer (0.74% of a layer), seed 42, 20,000 contexts, the
correction at 2e-5, every update's gradient norm clipped at 10, the frozen model in half precision (through
`LSAE_MODEL_DTYPE`; later configs carry it). Rented A100 80 GB, commit cea6504, clean tree, the pinned token file.
Compared with `il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42`. Plan: `plans/archive/2026-12-08-large-models.md`.
Sections 1 to 6 were written from the training log (read during the run) and the digest; validation and test were
then printed together by the table script. Nothing was chosen on either.

## 1. Health

- Fit: peak 69.2 GiB on an 80 GB card; 3.90 hours of training, of which 0.84 is the probe (digest h).
- Count (observed): 1.00 K over the last 500 steps; the scale solved at scoring is 1.003; the highest 50-step mean in
  the first 1,000 steps is 1.11 K; multiplier peak 0.7. (The digest's "reached the count: no" is the probe's two
  contexts at the last step, +1.5%.)
- No NaN. 11 of 139 windows with a spike (single batches at 2.8 nats at steps 650, 1,700 and 2,150); no 50-step
  window above 0.95 nats after step 100. 2.1% of updates were clipped; the largest gradient norm before the clip
  was 140, the median 3.6.
- On the probe batch the KL moves by +1.4% over the last 10% of steps (two contexts; the training KL still falls:
  0.538 then 0.526 over the last two 500-step windows).

## 2. Timeline

- Through steps 600 to 620 and 806 to 860, where the unclipped runs of this arm broke at 3e-5 and at 2e-5: one batch
  at 2.83 nats (step 616, gradient norm 126 before the clip), then back under 1.2. Observed.
- The correction's matrices are at 90% of their final change by step 2,050, the thresholds at 90% of their movement
  by step 2,350; they move 0.18 of their start, and their mean ends at 1.05.
- Level with the cut-off's run until step 1,500 (training KL 0.793 and 0.741 against 0.793 and 0.740 over steps 500
  to 1,500), then below it in every 500-step window: 0.710 against 0.779, 0.664 against 0.746, 0.629 against 0.686,
  0.583 against 0.631, 0.559 against 0.608, 0.538 against 0.590, 0.526 against 0.574.

## 3. Comparison (seed 42)

| | Tracked cut-off | This run | Difference |
|---|---|---|---|
| Validation KL at exactly K | 0.5659 | 0.5180 | -8.5% |
| Test KL at exactly K | 0.5675 | 0.5201 | -8.4% |
| Training KL, last 500 updates | 0.5741 | 0.5261 | -8.4% |
| Top-1 agreement, test | 0.6647 | 0.6797 | |
| Loss increase, test (nats) | 0.3492 | 0.3065 | |

Top-k at this count on this model has not been run.

## 4. Predictions

1. No 50-step window above 2 nats after step 100, through the updates that broke the unclipped runs: **confirmed**
   (highest 0.95).
2. Count (peak under 1.35 K, multiplier under 5, mean threshold 0.9 to 1.2, last 500 steps within 2% of K, scale
   0.98 to 1.02): **confirmed** (1.11; 0.7; 1.05; 1.00; 1.003).
3. Peak memory under 78 GB: **confirmed** (69.2 GiB).
4. Test KL below the tracked cut-off's: **confirmed**, and by more than the 0% to 5% expected (8.4%). Below top-k's:
   **not measured**.

## 5. Where the difference comes from

The split across layers is the method's on every model: 59 to 112 neurons a token in each of the first 20 layers
and 110 to 239 in each of the last 20, 239 in the last (the cut-off keeps 125 to 134 everywhere). Overlap with
top-k's kept set 0.560 (the cut-off's: 0.677).

## 6. Surprises

- The gain over the untrained cut-off is larger here (8.4%) than on Qwen3-8B at this count in the first recipe
  (2.5%), and it opens at step 1,500, not in the last 1,500 updates. Two things differ from that run besides the
  model: the clip and the rate. Which matters is what the Qwen3-8B pair in the stable recipe is for.
- The cut-off's run met far larger gradients than this one (670, 564 and 364 against 140) and has the same number
  of windows with a spike.

## 7. Verdict

**Keep.** On Qwen3-14B at 128 a layer the method holds its count and is 8.4% below the tracked cut-off on seed 42,
above the plan's 2% line. One seed; top-k not run.
