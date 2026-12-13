# Large models: state (9 Dec 2026, 10:05 UTC): done

Plan: `2026-12-08-large-models.md`. Report: the section "Qwen3-8B and Qwen3-14B in one stable recipe" of
`2026-11-27-improvement-loop-report.md`.

## Where it stands

- No machine is listed. Credit $4.64 of $50.69.
- Results (seed 42 unless said, test KL at exactly K): Qwen3-14B the method 0.6616 and 0.5201 against the tracked
  cut-off's 0.7020 and 0.5675 at 64 and 128 a layer; Qwen3-8B the method 0.5390 at 128 a layer and, on seed 0 at 64
  a layer (the cell that collapsed), 0.6438.
- The cluster's job is ready: `bash scripts/cluster/start_here.sh`, instruction `scripts/cluster/README.md`, on
  `main` and `rewrite/pipeline`. 72 runs with downstream tasks; results upload to the private dataset.

## Open, for the lead author

1. Send the co-author the Hugging Face token (write permission).
2. After the cluster: `hf download` into a folder of its own, then `scripts/refresh_report.py`,
   `scripts/improve_tables.py` and `scripts/paper_tables.py`; the report's and the paper's large-model sections are
   then rewritten on three seeds.
3. Whether the tracked, clipped form is "the method" for the two small models too (their three-seed tables predate
   both).
4. The MCQA logit difference kept by the one large-model run scored so far (0.029) wants a look once a baseline has
   been scored beside it.
