# Improvement loop: state (updated 28 Nov 2026, 06:50 UTC)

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

- **Done: rounds 1 and 2; B1, B2, B3, B6; B4 at 1, 2 and 4 times the tokens with B5's report** (all in the log).
  Noise line 4.3% for one seed, 2.9% for three-seed means. Set-up: 8 contexts an update, the correction at 1e-4,
  thresholds at 0.1, fresh text from the extended token file.
- **B4/B5 so far:** at 64 a layer the old joint arm is 11.6%, 14.7% and 11.0% below the baseline at 40,000, 80,000
  and 160,000 contexts (each at its best rate, 1e-4). No run has flattened; all are under-trained.
- **Wave 3** (launched 06:44 UTC from commit de645c3):
  - `ilb4l`, 4 machines, `configs/improve-b4-long/`: both arms at 1e-4 and 3e-5 on the whole pool (297,000
    contexts, 37,125 updates). Ends about 12:15 UTC; machines' deadline 13:35.
  - `ilref`, 7 machines, `configs/improve-ref/`: both arms at 128 a layer (three rates), seeds 0 and 1 at 64, 32
    and 256 a layer at 1e-4. Ends about 08:40 UTC.
- **Do not edit tracked files while a launch is shipping**, and commit edits to tracked files in the same command.

## Waiting for a postmortem

- Wave 3's 18 runs.

## Next three actions

1. When `ilref` lands: digests, postmortems, index; three-seed means at 64; the two arms' grid at 128; 32 and 256.
2. When `ilb4l` lands: close B4 and B5 (is either arm flat at the longest run; does the lead hold). B is then
   done and method candidates may run.
3. Candidates at 64 a layer, one change per run, 40,000 fresh contexts first: thresholds in the layer's cut-off
   (rate 0.005); one threshold a layer; D1 and D2 (`topk_scaled` with `learn_split`, from the trained baseline on
   a constant rate at the first run's floor, the baseline given the same continuation). Hypotheses first.

## Money

- Before the cap was set: $11.32.
- Under the $200 cap (from 28 Nov 00:51 UTC, credit then $275.72; floor $75.72): $29.94 spent by 06:35 UTC
  (credit $245.78): round 2's remainder, B2 $0.20, wave 1 $6.88, wave 2 $18.16. Wave 3 running, planned $19.
