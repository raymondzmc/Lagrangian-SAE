# Improvement loop: state (updated 28 Nov 2026, 19:40 UTC)

Re-read after any break: the brief with its amendments, this file, `runs/INDEX.md`, the log's last round, `runs/SCHEMA.md`.

## Rules in force that differ from the skill's defaults

- **No approvals.** Plan a round, post one line with its planned cost, launch, write the postmortems, go on.
- **Hard cap $200 from 28 Nov 00:51 UTC** (credit then $275.72): no launch that takes credit under **$75.72**; check the balance before every launch. Machines destroyed as soon as their runs are verified here. A run failing twice for one reason is not retried. Three families without progress does not end the loop.
- **Settings (A):** 32, 64, 128, 256 neurons a layer a token (K = 896, 1,792, 3,584, 7,168); main 64. Done: beats the fairly tuned baseline at 64 and 128 on both models over three seeds (lower in every seed, 15% lower on average) and not worse on average at 32 and 256.
- **Set-up before methods (B)**, on each model. A single-seed difference under three times the paired noise is "not distinguishable".
- **Verdicts (C):** at matched tokens, both arms' final slopes stated, "under-trained" if still improving.
- Everything is chosen on validation KL at exactly K (`validation_at_k`), never on test. Commit and push the records after every run; no Claude or Anthropic author line. No tracked edits while a launch ships.

## Now

- **Qwen3-0.6B set-up (part B, closed):** 8 contexts an update, correction 1e-4, 40,000 fresh contexts, noise lines 4.3% (one seed) and 2.9% (three-seed means); every run under-trained.
- **Kept form:** joint arm, thresholds in the layer's cut-off (`mask.units: layer_cut`), all from 1, rate 0.005, one-sided multiplier, correction 1e-4, and since round 5 kernel width 0.5 (`mask.bandwidth`). With width 0.2 (round 4, test, three seeds): 64 a layer 16.1% below the baseline, every seed: beats. 128 a layer 13.0%: neither. Seed 42: 32 a layer 15.3%, 256 a layer 12.2%.
- **Open for the lead author (log, round 3):** mask arms keep K a token on average, the baseline exactly K at every token; most of the lead comes from that. Working under "K on average".
- **Round 6** (`configs/improve-r6/`, 11 runs, label `ilr6`, `logs/collect-ilr6.log`): launched 19:10 UTC, ends about 21:00. Width 0.5 on seeds 0 and 1 at 128, three seeds at 64, seed 42 at 32 and 256; at 128 width 1.0, width 0.5 with correction 3e-5, width 0.5 with thresholds 0.01; thresholds untrained at 64 (ablation).
- **Round 5's last run** (round 4's kept form at 160,000 contexts; label `ilr5`, machine 63050108): ends about 20:15 UTC.
- **Qwen3-1.7B baseline set-up** (`configs/improve-b17/`): first seven runs read (log). Best rate 1e-4 at 64 (0.5480), 3e-5 at 128 (0.4049, grid edge); data order moves a run at 1e-4 by 4.7%. Extension of four runs (label `ilb17b`, launched 19:30 UTC, ends about 21:00): 1e-5 at both counts, data order 0 at 3e-5 at both.
- **Round 7, first part** (`configs/improve-r7/`, label `ilr7`): the baseline's seeds 0 and 1 at 32 and 256 a layer, four machines, launched about 19:45 UTC (planned $2).

## Waiting for a postmortem

- Round 5's long run; round 6's 11 runs; the four extension runs on Qwen3-1.7B; the four baseline seeds at 32 and 256.

## Next three actions

1. Round 6: digests, postmortems (validation first), verdicts, index, log. Pass rule on test at 128 over three seeds for width 0.5 (baseline 0.3303/0.3359/0.3287); re-check 64 (baseline 0.4282/0.4326/0.4323).
2. If 128 passes: the kept form's seeds 0 and 1 at 32 and 256 on Qwen3-0.6B; the kept form on Qwen3-1.7B at 64 and 128 on three seeds against the baseline at its chosen rate, with the same grid of the correction's rate on seed 42. If not: cross-run review, next lever or family.
3. Qwen3-1.7B extension: read, choose the baseline's rate at each count (lowest validation KL averaged over data orders), set the noise line.

## Money

- Before the cap: $11.32. Under the cap: $69.64 spent by 19:40 UTC (credit $206.08, floor $75.72). Running: round 6 (planned $5.50), round 5's long run, the 1.7B extension (planned $3), round 7's baselines (planned $2).
