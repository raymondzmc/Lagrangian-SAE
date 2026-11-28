# Improvement loop: state (updated 28 Nov 2026, 14:10 UTC)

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

- **Part B is closed** (log: B1 to B6, B5 final). Set-up on Qwen3-0.6B: 8 contexts an update; the correction at
  1e-4; thresholds 0.1 for the old arm; the extended token file, every context once; validation KL at exactly K
  (592 contexts); noise lines 4.3% (one seed) and 2.9% (three-seed means). No run converges even at 297,000
  contexts, so verdicts name their token count and slopes and carry the under-trained flag.
- **Where the old joint arm stands** (40,000 contexts): 64 a layer, three seeds: 12.4% below the baseline on test,
  lower in every seed (needs 15%). 128: 10.1%. 32: 14.7%. 256: 4.2%. Lead at 64 is 11% to 15% at every length.
- **Round 3** (9 candidate runs at 64 a layer, seed 42, `configs/improve-r3/`, 5 machines, label `ilr3`, collector
  `logs/collect-ilr3.log`): launched 13:57 UTC from commit 360197d; one machine replaced at 14:00. Ends about
  15:50 UTC. Targets at this seed: baseline 0.4304, old joint arm 0.3807; pass needs under 0.366.

## Waiting for a postmortem

- Round 3's 9 runs.

## Next three actions

1. Round 3: digests, postmortems (1 to 6 before test KL), verdicts under C, index, cross-run review, log.
2. Take the best candidate (if it is more than 4.3% below the old joint arm at seed 42) to seeds 0 and 1 at 64 and
   to 128 a layer; if none is, switch family (the next: what the correction itself leaves on the table).
3. A candidate that passes at 64 and 128 on three seeds: 32 and 256 (not worse), the remove-one ablation, then
   Qwen3-1.7B (its half-batch penalty checked first).

## Money

- Before the cap was set: $11.32.
- Under the $200 cap (from 28 Nov 00:51 UTC, credit then $275.72; floor $75.72): $48.18 spent by 13:51 UTC
  (credit $227.54). Round 3 running, planned $5.
