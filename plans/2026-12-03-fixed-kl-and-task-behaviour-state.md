# Fixed-KL and task behaviour: state (updated 3 Dec 2026, 20:40 UTC)

Brief: `2026-12-03-fixed-kl-and-task-behaviour.md`. Log: `2026-12-03-fixed-kl-and-task-behaviour-log.md`. Re-read both after any break.

## Current step

Steps 1 and 2 done (log). Code for steps 3 to 5 written and tested (commit ee6e0e5): the published recipe
(`trainable.loss: fvu_plus_matched_kl`, `optim.matrix_optimizer: muon`, configs in `configs/fixedkl-pub/`, hypotheses
written), `scripts/behaviour.py`, `scripts/sae_reference.py`, data in `data/behaviour/` (not tracked; made by
`scripts/prepare_behaviour_data.py`). Launching the full-size checks.

## Running

- `fkc` done and destroyed ($0.30): the published recipe trains on both models within memory; behaviour passed its
  quick check on both models; one 0.6B arm takes 3 min in full.
- `fkt` (A100 80 GB): transcoders of both models (quick then full), then the Qwen-Scope SAEs on Base (quick then
  full). ~2 h.
- Step 4 (launched 20:15 after the training check passed on both models): `fkp06a` (0.6B, 64, both forms), `fkp06b`
  (0.6B, 128), `fkp17a` (1.7B, 64), `fkp17b` (1.7B, 128), `fkp06l` (0.6B, bypass form, 160,000 contexts); behaviour on
  each after training. `fkr06a`, `fkr06b`: repeats of top-k at 32 and 256 a layer (0.6B, seeds 0 and 1) with weights
  kept, then behaviour. `fkpr`: the probing repeat of the method at 1e-4 on 1.7B at 64. Planned ~$8.40.
- `fkp06b` relaunched on another machine (the first downloaded at 53 Mb/s; host 254084 excluded).
- Behaviour set (launched 20:40): `fkb06` (25 Qwen3-0.6B arms), `fkb17a`-`c` (10 Qwen3-1.7B arms each, the unmodified
  model on `a`). Planned ~$3.60.
- Collectors: `logs/collect-fkc.log`, `logs/collect-fkt.log`; job files in the session scratchpad `jobs/`.

## Next three actions

1. Fetch and verify each machine's results; digests and postmortems of every training run.
2. Step 6 (fixed-KL pilot) once steps 2 and 5 are in.
3. Postmortems of step 4; add its targets and the transcoders' to the fixed-KL table.

## Money

Cap $40. Spent $0.00 before these launches. Credit $52.45. Planned: `fkc` ~$0.55, `fkt` ~$2.40.
