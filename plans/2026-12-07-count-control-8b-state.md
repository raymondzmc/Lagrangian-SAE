# Count control on Qwen3-8B: state (8 Dec 2026, 03:43 UTC)

Plan: `2026-12-07-count-control-8b.md`.

## Current step

Three machines are running. The early check of the first Qwen3-8B run **passed** (64 a layer, step 400): count 0.95
to 1.07 K from step 50 on, multiplier peak 1.71 (the method as run: 31.8), mean threshold 1.014 (2.02). The
second Qwen3-8B run was launched on that.

## Running

| Label | Machine | What | Launched (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `rps` | 64684481, RTX 4090 | the tracked form at 64 a layer on Qwen3-0.6B, then Qwen3-1.7B | 8 Dec 02:09 | 170 min | $0.42 an hour |
| `rp8a` | 64686614, A100 80 GB | the tracked form at 64 a layer on Qwen3-8B; expected to finish about 10:00 | 8 Dec 02:25 | 540 min (11:23) | $0.89 an hour |
| `rp8b` | 64697257, A100 80 GB | the tracked form at 128 a layer on Qwen3-8B; expected to finish about 11:30 | 8 Dec 03:42 | 520 min (12:21) | $1.05 an hour |

A detached collector (`scripts/collect.py`) fetches each machine's results and destroys it when they verify; logs in
`logs/collect-<label>.log`. The $0.89 offer for `rp8b` failed to start twice (stale); the next offer with
reliability above 0.99 was $1.05.

## Next three actions

1. Early check of `rp8b` at step 400 (about 04:55 UTC), by the plan's rule.
2. Digest and postmortem of each run as it lands; `python scripts/improve_tables.py repair` for the tables.
3. The report's Qwen3-8B section, the paper's Section 4.7 and abstract, the round log, cost.

## Money

Credit $20.46 at the start, $18.61 at 03:40. Expected total about $16; at most $18.10 if every machine runs to its
deadline.
