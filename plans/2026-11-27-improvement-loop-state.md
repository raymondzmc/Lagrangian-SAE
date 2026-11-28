# Improvement loop: state (updated 28 Nov 2026, 20:23 UTC)

Re-read after any break: the brief with its amendments, this file, `runs/INDEX.md`, the log's last round, `runs/SCHEMA.md`. Update and push this file at every launch.

## Rules in force that differ from the skill's defaults

- **No approvals.** Plan a round, post one line with its planned cost, launch, write the postmortems, go on.
- **Hard cap $200 from 28 Nov 00:51 UTC** (credit then $275.72): no launch that takes credit under **$75.72**; check the balance before every launch. Machines destroyed as soon as their runs are verified here. A run failing twice for one reason is not retried.
- **Settings (Amendment 1, A):** 32, 64, 128, 256 neurons a layer a token (K = 896, 1,792, 3,584, 7,168); main 64. Done: beats the fairly tuned baseline at 64 and 128 on both models over three seeds (lower in every seed, 15% lower on average) and not worse on average at 32 and 256.
- **Amendment 2 (28 Nov, 19:36 UTC):** the method is the kept form below; develop it, do not replace it. (A) "K per token" is K on average over tokens for mask arms; say so in every table. (B) A second baseline is required: the untrained per-layer cut-off calibrated to K on average with the trained correction on the same three-rate grid, three seeds at 64 and 128, seed 42 at 32 and 256; every result is reported against both baselines, and the best form with the same count at every token is reported too. (C) After round 6 the form is frozen: no single-change round on Qwen3-0.6B unless worth more than 3% on validation; a result within one point of 15% is reported as it is. (D) Qwen3-1.7B now with the frozen form: three seeds at 64 and 128, seed 42 at 32 and 256, both baselines. (E) One reference: the frozen form without the correction at 64 and 128, seed 42, against top-k alone and the earlier mask alone. (F) Then on both models the remove-one ablation and one run of the frozen form at 160,000 contexts at 128.
- **Set-up before methods (B)** on each model; a single-seed difference under three times the paired noise is "not distinguishable". **Verdicts (C):** at matched tokens, both arms' final slopes, "under-trained" if still improving.
- Everything is chosen on validation KL at exactly K (`validation_at_k`), never on test. Commit and push the records after every run; no Claude or Anthropic author line. No tracked edits while a launch ships.

## Now

- **Qwen3-0.6B set-up (closed):** 8 contexts an update, correction 1e-4, 40,000 fresh contexts; noise lines 4.3% (one seed), 2.9% (three-seed means); every run under-trained.
- **Kept form:** joint arm, thresholds in the layer's cut-off (`mask.units: layer_cut`), all from 1, rate 0.005, one-sided multiplier, correction 1e-4, kernel width 0.5 since round 5 (`mask.bandwidth`; round 6 decides between 0.5 and 1.0 on validation, then the form is frozen). With width 0.2 (round 4, test, three seeds): 64 a layer 16.1% below top-k with the correction, every seed: beats. 128 a layer 13.0%: neither. Seed 42: 32 a layer 15.3%, 256 a layer 12.2%.
- **Round 6** (`configs/improve-r6/`, 11 runs, label `ilr6`, six machines, `logs/collect-ilr6.log`): launched 19:10 UTC, ends about 21:00. Width 0.5 on seeds 0 and 1 at 128, three seeds at 64, seed 42 at 32 and 256; at 128 width 1.0, width 0.5 with correction 3e-5, width 0.5 with thresholds 0.01; at 64 the thresholds untrained (which is Amendment 2's cut-off baseline at 1e-4, seed 42).
- **Round 5's long run read (20:00 UTC):** round 4's form at 160,000 contexts, 64 a layer: validation 0.2944, -16.1% against top-k at the same tokens; the lead holds.
- **Qwen3-1.7B baseline set-up** (`configs/improve-b17/`): first seven runs read (log): 1e-4 best at 64 (0.5480), 3e-5 at 128 (0.4049, grid edge); data order moves a run at 1e-4 by 4.7%. Extension (label `ilb17b`, four machines, launched 19:30 UTC, ends about 21:00): 1e-5 at both counts, data order 0 at 3e-5 at both.
- **Round 7, first part** (`configs/improve-r7/`, label `ilr7`, four machines, launched 19:35 UTC before Amendment 2 arrived, ends about 20:35): top-k with the correction on seeds 0 and 1 at 32 and 256 a layer.
- **Cut-off baseline (Amendment 2, B)**, launched 19:42 UTC (Qwen3-0.6B, ends about 21:30) and 19:52 UTC (Qwen3-1.7B, ends about 21:30; seven of its machines rented at up to $0.68/h, the market under $0.60 was used up): Qwen3-0.6B `configs/improve-cutoff/` (11 runs, label `ilcb06`, six machines: three rates at 64 and 128 on seed 42, seeds 0 and 1 at 1e-4, 32 and 256); Qwen3-1.7B `configs/improve-cutoff17/` (8 runs, label `ilcb17`, eight machines: four rates at 64 and 128, seed 42).
- **Round 6, two runs again** (label `ilr6b`, two machines, launched 20:22 UTC, ends about 21:15): width 0.5 at 64 seed 42 and width 1.0 at 128; their first machine lost its network before training and was dropped.

## Waiting for a postmortem

- Nothing finished is unread. Running, postmortems due as they land: round 6's 11, the 1.7B extension's 4, round 7's 4, the cut-off baseline's 19.

## Next three actions

1. Read what lands first (round 5's long run about 20:15, round 7's four top-k seeds about 20:35): digests, postmortems, index, log.
2. Round 6 when it lands: digests, postmortems (validation first), index, log; fix the kernel's width on validation and freeze the form; report against both baselines at 64 and 128 (three seeds, test).
3. After round 6: E's reference (the frozen form without the correction, 64 and 128) and the frozen form on Qwen3-1.7B (D) on the four rates at seed 42; read the 1.7B extension and fix top-k's rate per count; then seeds for every arm there.

## Money

- Before the cap: $11.32. Under the cap: $70.94 spent by 19:38 UTC (credit $204.78, floor $75.72). Running, planned: round 6 $5.50, the 1.7B extension $3, round 7's first part $2, the cut-off baseline $5 and $6.
