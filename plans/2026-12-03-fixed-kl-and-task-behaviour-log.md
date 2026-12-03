# Fixed-KL and task behaviour: log

## Step 1. Checkpoints (3 Dec, no spend)

- Our arms: `model.name` in every `configs/improve-*` file is `Qwen/Qwen3-0.6B` or `Qwen/Qwen3-1.7B`, the
  post-trained (chat) checkpoints, not `-Base`.
- Transcoders: `mwhanna/qwen3-0.6b-transcoders-lowl0` and `mwhanna/qwen3-1.7b-transcoders-lowl0`; their
  `config.yaml` names `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B`, input hook `mlp.hook_in` (the MLP's input after its
  norm), output hook `mlp.hook_out`. Per layer 163,840 features, `W_enc`, `W_dec`, `b_enc`, `b_dec` in bfloat16, no
  threshold and no skip matrix, so circuit-tracer's loader applies a ReLU. Same checkpoint as our arms.
- SAEs: Qwen-Scope (arXiv 2605.11887) for Qwen3-1.7B are `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` and `..._L0_100`:
  top-k SAEs (k = 50 and 100) of width 32,768 on the residual stream after each decoder layer, trained on
  `Qwen/Qwen3-1.7B-Base`. A different checkpoint: they are run on Base, with KL and loss measured against Base, and
  labelled "across checkpoints". No arm is trained on Base.

## Step 2. Fixed-KL table from existing runs (3 Dec, no GPU)

`scripts/fixedkl_tables.py` (tables in `2026-12-03-fixed-kl-and-task-behaviour-tables.md`). Linear in KL against the
logarithm of the count, as the brief says (the report's earlier "count needed for a fixed KL" table used log KL;
the two differ by under one neuron a layer at these targets). Targets: tuned top-k's three-seed test mean at 64 and
128 a layer. The method needs 38 (37 to 40 over seeds) and 85 (81 to 91) a layer on Qwen3-0.6B, 43 (43 to 43) and
92 (90 to 95) on Qwen3-1.7B: 0.60, 0.66, 0.67 and 0.72 times top-k's count. The lead author's 39, 85, 43, 92 are
confirmed (39 is 38.5). The tracked cut-off needs 53, 106, 55, 109. Targets from steps 3 and 4 to be added.
