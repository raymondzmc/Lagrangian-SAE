# Fixed-KL and task behaviour: state (updated 3 Dec 2026, 19:50 UTC)

Brief: `2026-12-03-fixed-kl-and-task-behaviour.md`. Log: `2026-12-03-fixed-kl-and-task-behaviour-log.md`. Re-read both after any break.

## Current step

Step 1 done (no spend): our arms use `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (the post-trained checkpoints). The
transcoders `mwhanna/qwen3-{0.6b,1.7b}-transcoders-lowl0` name the same checkpoints (`config.yaml`). The Qwen-Scope
SAEs (`Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_{50,100}`) were trained on `Qwen/Qwen3-1.7B-Base`: run on Base, labelled
"across checkpoints". No new arm is trained because of it.

## Running

Nothing. No machine rented.

## Next three actions

1. Step 2: fixed-KL table from the existing three-seed test means (no GPU).
2. Step 4: read Appendix A of arXiv 2610.24521; implement the published recipe (top-k by |activation|, zero for
   dropped, two forms, reconstruction + rescaled KL, Muon/Adam, warm-up 200, no decay); unit tests.
3. Steps 3 and 5: inference scripts (transcoders with every MLP replaced, SAE one site; benchmarks, MIB behaviour,
   second text, per-token table); one full-size check on one machine, then launch.

## Money

Cap $40 for this task. Spent $0.00. Credit at the start $52.45.
