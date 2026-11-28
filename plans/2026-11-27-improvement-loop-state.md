# Improvement loop: state (updated 28 Nov 2026, 01:05 UTC)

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

- **Round 2** (14 runs at 5%, 8 machines, label `ilr2`, collector `logs/collect-ilr2.log`): training since 00:13
  UTC under the brief as it stood. Three runs are here with digests (`joint-layerthr`, `joint-thr0.01`,
  `joint-thr0.03`); machines finish between 01:55 and 02:15. Its 10,000-step pair is B4's first evidence.
- **Part B, wave 1** (16 runs, `configs/improve-b1/`, 8 machines, label `ilb1`, collector
  `logs/collect-ilb1.log`): launched 00:59 UTC from commit a34aae4; done about 02:50. Planned cost $7.50.
- **B2** gradient agreement on round 1's three 5% checkpoints (label `ilb2`, one machine, launched 01:00 UTC;
  writes `gradient_agreement.json` into each run), $0.30.

## Waiting for a postmortem

- Round 2's 14 runs, as they arrive. Then wave 1's 16.

## Next three actions

1. Round 2: digests, postmortems (sections 1 to 6 before test KL), verdicts under C, index, round result, push.
2. B2: read the three `gradient_agreement.json`; write them into the log.
3. Wave 1: paired noise first; re-read round 1 and round 2 against it and mark what is unconfirmed; choose the
   batch level and the mask's rate; then plan B4's learning curves (decide repeated passes or fresh text from
   round 2's 10,000-step pair).

## Money

- Spent before the cap was set: $11.32 (credit $187.04 at the start; $275.72 at 00:51 UTC after a top-up).
- Under the cap: $0 of $200 so far, apart from round 2's machines still running (about $6 to come).
