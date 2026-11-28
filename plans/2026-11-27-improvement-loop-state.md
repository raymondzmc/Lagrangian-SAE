# Improvement loop: state (updated 28 Nov 2026, 02:10 UTC)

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

- **Round 2 is closed:** 14 postmortems, index lines, the result and decision in the log. Nothing kept or dropped
  as a method (one seed, under-trained, noise not measured). Forward to 64 a layer after B: thresholds in the
  layer's cut-off at rate 0.005; one threshold a layer; D1 as the amendment words it.
- **B2 is done** (in the log): one batch of 8 contexts has a gradient cosine of 0.045 (correction) and 0.012 to
  0.016 (thresholds); the correction memorises its training contexts in one pass.
- **Part B, wave 1** (16 runs, `configs/improve-b1/`, 8 machines, label `ilb1`, collector
  `logs/collect-ilb1.log`): launched 00:59 UTC from commit a34aae4; done about 02:50.

## Waiting for a postmortem

- Wave 1's 16 runs.

## Next three actions

1. Fresh text for B4: extend the Qwen token file past its 43,000 contexts (rows 0 to 43,000 unchanged), pin its
   hash, let a run's training rows be two spans. Longer runs then read contexts no run has seen.
2. Wave 1 when it lands: B1's paired noise first; re-read rounds 1 and 2 against it in the log; B3's batch level
   and rate; the mask's rate at 64; B6's table.
3. B4: both arms at the chosen level over the three rates at 1x on the new text, then 2x and 4x at each arm's best
   two rates (8x only if a 4x run still improves by more than 1% over its last 20% of tokens). Post the cost line.

## Money

- Before the cap was set: $11.32.
- Under the $200 cap (from 28 Nov 00:51 UTC, credit then $275.72): round 2's remainder about $4.50, B2 $0.20,
  wave 1 running (planned $7.50). Credit $266.81 at 02:01 UTC. Floor: $75.72.
