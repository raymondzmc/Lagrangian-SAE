# Count control on Qwen3-8B: state (8 Dec 2026, 13:50 UTC)

Plan: `2026-12-07-count-control-8b.md`.

## Current step

**Done.** The four runs are on the laptop with digests and postmortems; the report has the section "The count
control repaired" (tables from `python scripts/improve_tables.py repair`); the round log has the entry.

Result (seed 42): with the method's cut-off following the batch, the count holds at K on Qwen3-8B, and the method is
11.6% and 12.7% below top-k at 64 and 128 a layer and 7.1% and 2.5% below the tracked cut-off. On Qwen3-0.6B and
Qwen3-1.7B the change moves the validation KL by +1.3% and -1.5%. The 64-a-layer run on Qwen3-8B was scored from its
checkpoint as trained (no `final.json`; see the report).

## Running

Nothing. The account lists no instance; no collector is running.

## Next three actions

None in this task. Open, for the lead author: seeds 0 and 1 of the tracked form on Qwen3-8B; whether the tracked form
becomes the method (the three-seed tables are of the method without it).

## Money

Credit $20.46 at the start, $0.70 now. Spent $19.76.
