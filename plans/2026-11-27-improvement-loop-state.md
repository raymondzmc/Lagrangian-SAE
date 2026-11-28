# Improvement loop: state (updated 28 Nov 2026, 17:20 UTC)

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

- **Part B closed. Rounds 1 to 4 closed** (log). Set-up on Qwen3-0.6B: 8 contexts an update; the correction at
  1e-4; the extended token file, every context once; validation KL at exactly K (592 contexts); noise lines 4.3%
  (one seed), 2.9% (three-seed means); every run is under-trained, so verdicts name tokens and slopes.
- **The kept form:** the joint arm with thresholds measured in the layer's cut-off (`mask.units: layer_cut`), all
  starting at 1, rate 0.005, the multiplier, the correction at 1e-4. No trained numbers beyond the old arm's.
  **Test KL at 40,000 contexts, three seeds:** 64 a layer: 16.1% below the baseline, lower in every seed: beats.
  128 a layer: 13.0% below, lower in every seed: neither. Seed 42: 32 a layer 15.3% below; 256 a layer 12.2%.
- **Open question for the lead author (in the log, round 3):** mask arms keep K a token on average, the baseline
  exactly K at every token; most of the lead comes from that freedom. Working under "K on average".
- **Round 5** (11 runs, `configs/improve-r5/`, label `ilr5`, collector `logs/collect-ilr5.log`, results only):
  launched 17:09 UTC; one queue moved twice to a new machine (set-up failures), running since 17:14. Short runs end
  about 19:05 UTC, the 160,000-context run about 20:15. Single changes to the kept form at 128 a layer.
- **Qwen3-1.7B set-up:** 100-step check running (label `ilc17`, since 17:11 UTC); then `configs/improve-b17/`
  (7 baseline runs: three rates at 64 and 128 a layer, the data-order pair), planned $5.

## Waiting for a postmortem

- Round 5's 11 runs; the two check runs on Qwen3-1.7B (read, no postmortem); then the seven set-up runs.

## Next three actions

1. When the 1.7B check is in: read it (files, digest, probe overhead under 10%, memory), launch `improve-b17`.
2. Round 5: digests, postmortems, verdicts, index, log. Choose on validation what goes into the kept form at 128;
   run the chosen form on seeds 0 and 1 at 128 (and at 64 if it changed) and apply the pass rule on test.
3. If 128 passes on Qwen3-0.6B: seeds 0 and 1 at 32 and 256, the remove-one ablation, then the kept form on
   Qwen3-1.7B at 64 and 128 (three seeds) against its tuned baseline. If it does not: the cross-run review and the
   next family.

## Money

- Before the cap was set: $11.32.
- Under the $200 cap (from 28 Nov 00:51 UTC, credit then $275.72; floor $75.72): $57.30 spent by 17:05 UTC
  (credit $218.42). Round 5 (planned $6.50) and the 1.7B check running.
