# Improvement loop: state (updated 29 Nov 2026, 01:38 UTC)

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
- **Frozen form (round 6, 21:50 UTC):** joint arm, thresholds in the layer's cut-off (`mask.units: layer_cut`), all from 1, rate 0.005, one-sided multiplier, correction 1e-4, kernel width 0.5 (0.2 is equivalent on validation). Test, three seeds, against top-k with the correction: 64 a layer -15.7%, every seed: beats; 128 a layer -13.9%: neither, reported as it is. Seed 42: 32 a layer -16.1%, 256 a layer -12.8%. No more single-change rounds on Qwen3-0.6B.
- **In and written up (00:10 UTC):** E's 6 runs on Qwen3-0.6B and the frozen form's 8 on Qwen3-1.7B (best rate 3e-5 at both counts: 0.4727 at 64, 0.3487 at 128 on validation, 13.7% and 13.9% below top-k). **Launched 23:57 UTC:** the frozen form on 1.7B at 3e-5, seeds 0 and 1 at 64 and 128, seed 42 at 32 and 256 (`configs/improve-d17/*corr3e-05*`, 6 runs, label `ild17s`, six machines, ends about 01:30).
- **Round 5's long run read (20:00 UTC):** round 4's form at 160,000 contexts, 64 a layer: validation 0.2944, -16.1% against top-k at the same tokens; the lead holds.
- **Qwen3-1.7B top-k set-up closed (21:00 UTC, log):** rate 1e-4 at 64 a layer, 3e-5 at 128 (32 and 256 take their neighbour's); data-order noise up to 4.7%, so only three-seed results are read on this model. Its seed 1 at 64 and 128 and seed 42 at 32 and 256 (`configs/improve-d17/`, label `ild17t`, four machines) launched 21:05 UTC, end about 22:35.
- **Round 7, first part, read (20:36 UTC):** top-k's seeds 0 and 1 at 32 and 256 a layer, all within 3% of seed 42 (log).
- **Cut-off baseline (Amendment 2, B):** as first built (19 runs, in, postmortems owed) its count drifts to 1.1 to 1.8 times K while the correction trains, so it is scored far from where it trained (log). Run again with the cut-off kept calibrated (`mask.track_cut: 0.05`): Qwen3-0.6B 12 runs (label `ilct06`, six machines), Qwen3-1.7B 8 runs (label `ilct17`, eight machines), first launch failed on a bug of mine (fixed, $3.25 lost); launched again 22:07 UTC, end about 23:50.
- **Tracked cut-off on Qwen3-1.7B, grid in (01:28 UTC, postmortems owed):** best 1e-4 at 64 (0.5205; 3e-5 0.5229), 3e-5 at 128 (0.3684); count held within 0.5% of K. Its seeds 0 and 1 at 64 and 128 and seed 42 at 32 and 256 (`configs/improve-cutoff17/`, 6 runs, label `ilct17s`, six machines) launched 01:32 UTC, end about 03:45.
- **F launched 01:37 UTC** (`configs/improve-f/`): 160,000 contexts at 128 a layer, seed 42: Qwen3-0.6B the frozen form, top-k and the tracked cut-off (label `ilf06`, three machines, end about 04:30 and 08:00); Qwen3-1.7B the frozen form and top-k at 3e-5 (label `ilf17`, two machines, end about 12:30). Remove-one on Qwen3-1.7B at 64 and 128 (old joint arm; no correction; label `ilab17`, two machines, ends about 04:30).

## Waiting for a postmortem

- Nothing finished is unread (the 19 as-built cut-off runs are written up). Running: top-k's last 4 on 1.7B, the tracked cut-off baseline's 20, E's 6, the frozen form's 8 on 1.7B.

## Next three actions

1. As sets land: the tracked cut-off on Qwen3-0.6B (12 runs) and its grid on 1.7B (8): digests, postmortems, index, log; the frozen form's seeds on 1.7B (about 01:45); the tracked cut-off's seeds on 1.7B (about 03:45); the ablation and the long runs.
2. Tables against both baselines on both models (pass rule on test, three seeds at 64 and 128; 32 and 256), with the best exact-count form beside them (round 3's D1 and D2 on Qwen3-0.6B).
3. The final report (the brief's list), when F's runs are in or the cap is reached; nothing more is planned to launch.

## Money

- Before the cap: $11.32. Under the cap: $92.97 spent by 21:30 UTC (credit $182.75, floor $75.72). Running, planned: round 6's last run $0.50, top-k's last four on 1.7B $3, the tracked cut-off baseline $5 and $7.
