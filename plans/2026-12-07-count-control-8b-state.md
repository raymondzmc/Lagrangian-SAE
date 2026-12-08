# Count control on Qwen3-8B: state (8 Dec 2026, 02:26 UTC)

Plan: `2026-12-07-count-control-8b.md`.

## Current step

Two machines are running. The small check shows the tracked path works at full size (Qwen3-0.6B, first 180 steps:
count 1.0 to 1.2 K, multiplier peak 0.59, thresholds at 1.00).

## Running

| Label | Machine | What | Launched (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `rps` | 64684481, RTX 4090 | the tracked form at 64 a layer on Qwen3-0.6B, then Qwen3-1.7B | 8 Dec 02:09 | 170 min | $0.42 an hour |
| `rp8a` | 64686614, A100 80 GB | the tracked form at 64 a layer on Qwen3-8B | 8 Dec 02:25 | 540 min | $0.89 an hour |

A detached collector (`scripts/collect.py`) fetches each machine's results and destroys it when they verify; logs in
`logs/collect-rps.log` and `logs/collect-rp8a.log`.

## Next three actions

1. At step 400 of `rp8a` (about 03:20 UTC): the early check of the plan. Stop the machine if it fails.
2. If it passes and the credit covers it: launch `rp8b` (128 a layer), about $7.50.
3. Digests and postmortems as runs finish; the report's Qwen3-8B section and the paper's Section 4.7.

## Money

Credit $20.46 at the start. Committed: `rps` up to $1.20, `rp8a` up to $8.00 (its deadline).
