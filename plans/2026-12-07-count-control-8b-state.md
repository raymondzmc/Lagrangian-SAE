# Count control on Qwen3-8B: state (8 Dec 2026, 05:00 UTC)

Plan: `2026-12-07-count-control-8b.md`.

## Current step

Two machines are running. Both Qwen3-8B runs **passed the early check** at step 400: at 64 a layer the count is 0.95
to 1.07 K from step 50 on (1.00 at step 1,000), multiplier peak 1.71 (the method as run: 31.8), mean threshold 1.03;
at 128 a layer count 0.92 to 1.05 K, multiplier peak 1.35 (22.2), mean threshold 1.01. The small check is done and
its machine destroyed ($1.04): tracking costs nothing within noise on Qwen3-0.6B (+1.3% on validation) and
Qwen3-1.7B (-1.5%); postmortems in `runs/`.

## Running

| Label | Machine | What | Launched (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `rp8a` | 64686614, A100 80 GB | the tracked form at 64 a layer on Qwen3-8B; expected to finish about 10:00 | 8 Dec 02:25 | 540 min (11:23) | $0.89 an hour |
| `rp8b` | 64697257, A100 80 GB | the tracked form at 128 a layer on Qwen3-8B; expected to finish about 11:30 | 8 Dec 03:42 | 520 min (12:21) | $1.05 an hour |

A detached collector (`scripts/collect.py`) fetches each machine's results and destroys it when they verify; logs in
`logs/collect-<label>.log`. The $0.89 offer for `rp8b` failed to start twice (stale); the next offer with
reliability above 0.99 was $1.05.

## Next three actions

1. Digest and postmortem of each Qwen3-8B run as it lands; `python scripts/improve_tables.py repair` for the tables.
2. The report's Qwen3-8B section, the round log, cost.
3. The paper's Section 4.7, abstract and limitations.

## Money

Credit $20.46 at the start, $15.57 at 05:00. Spent: $4.89. Expected at the end: about $4 left.
