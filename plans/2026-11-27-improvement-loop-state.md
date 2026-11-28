# Improvement loop: state (updated 28 Nov 2026, 03:30 UTC)

Re-read in this order after any break: the brief with its amendments (`2026-11-27-improvement-loop.md`), this file,
`runs/INDEX.md`, the last round in the round log (`2026-11-27-improvement-loop-log.md`), `runs/SCHEMA.md`.

## Rules in force that differ from the skill's defaults

- **No approvals.** Plan a round, post one line with its planned cost, launch, write the postmortems, go on.
- **Hard cap $200 from 28 Nov 00:51 UTC**, when the account held $275.72: stop launching when credit would fall
  under **$75.72**. Check the balance before every launch; shrink a round that would pass the cap.
- Machines are destroyed as soon as their runs are verified on the laptop. A run that fails twice for the same
  reason is not tried a third time. Three families without progress does not end the loop.
- **Settings (Amendment 1, A):** 32, 64, 128, 256 neurons a layer a token (K = 896, 1,792, 3,584, 7,168); main 64;
  30% kept as one reference cell on seed 42. Done: beats the fairly tuned baseline at 64 and 128 on both models
  over three seeds (lower in every seed, 15% lower on average) and not worse on average at 32 and 256.
- **Set-up before methods (B):** no new method until B1 to B6 are done. A single-seed difference under three times
  the paired noise is "not distinguishable" (twice the spread for three-seed means).
- **Verdicts (C):** only at matched tokens, both arms' final slopes stated; "under-trained" if still improving;
  a plateau is checked at a second rate.
- **Candidates after B (D):** (1) rank by a learned per-neuron scale inside each layer, from the trained baseline,
  the multiplier kept so the split across layers is learned; (2) the learned split alone.
- Everything is chosen on validation KL at exactly K (`validation_at_k`), never on test.
- Commit and push the records after every run; no Claude or Anthropic author line.

## Now

- **Rounds 1 and 2 closed; B1, B2, B3, B6 done** (all in the log). Noise: seed alone 0%; data order 1.4% (baseline),
  0.3% (joint). Line for one seed: 4.3%; for three-seed means: 2.9%. Batch: 8 contexts an update, the correction at
  1e-4 at 64 a layer. Thresholds' rate 0.1. Bypass lead closed at 32 to 256 a layer.
- **Wave 2 = B4** (19 runs, `configs/improve-b4/`, 12 machines, label `ilb4`, collector `logs/collect-ilb4.log`):
  launched 03:22 UTC (4 machines from commit b12478d, 8 from e9d7dbb; same code). Both arms x 3 rates x budgets
  1, 2, 4 on the extended token file, plus the larger batch at 1e-3. Machines' deadline 07:49 UTC; the 4x runs end
  about 06:25.
- **Do not edit tracked files while a launch is shipping** (it cost 8 idle machines for 10 minutes).

## Waiting for a postmortem

- Wave 2's 19 runs (1x about 04:30, 2x about 05:45, 4x about 06:25 UTC).

## Next three actions

1. As wave 2 lands: digests; B5's table of the two curves on one axis (KL against tokens at each budget's end and
   inside runs; where they separate or meet; final slopes over the last 20% of tokens; whether the 5,000-step
   ordering holds); postmortems; decide whether any 4x run needs 8x.
2. After B: candidates at 64 a layer, one change per run, on the set-up B fixed: thresholds in the layer's cut-off
   (rate 0.005); one threshold a layer (D2 with a free count); D1 (scale inside each layer's ranking, multiplier
   kept, split learned, from the trained baseline on a schedule that does not restart the rate).
3. Then 128 a layer, three seeds, and Qwen3-1.7B (check its half-batch penalty first).

## Money

- Before the cap was set: $11.32.
- Under the $200 cap (from 28 Nov 00:51 UTC, credit then $275.72; floor $75.72): round 2's remainder about $4.50,
  B2 $0.20, wave 1 $6.88, wave 2 running (planned $19). Credit $264.49 at 02:47 UTC.
