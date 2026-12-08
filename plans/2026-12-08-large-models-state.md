# Large models: state (8 Dec 2026, 23:05 UTC)

Plan: `2026-12-08-large-models.md`.

## Current step

Run 1 is on a machine: the fit and timing check of the method on Qwen3-14B (30 updates), which goes straight on to
the full 128-a-layer run if its peak memory is under 77.5 GB.

## Running

| Label | Machine | What | Launched (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `l14a` | 64837693, A100 SXM4 80 GB, 503 GB RAM | check, then `il14-joint-cut-track-…-K5120-s42` | 8 Dec 23:02 | 780 min (9 Dec 11:54) | $1.23 an hour |

Collector: `logs/collect-l14a.log` (detached). The deadline is a first guess; it is to be reset from the check's
timing (start a new timer, then kill the old timer's shell before its sleep).

## Next three actions

1. Read the check: peak memory, seconds an update. Fix the memory if it does not fit.
2. Launch the tracked cut-off at 128 a layer on a second machine (`l14b`) with a deadline from the measured timing.
3. Early read of both runs at step 400 and step 1,500 (count, multiplier, stability at 3e-5).

## Money

Credit $50.69 at the start. Committed: `l14a` about $11 (at most $16 at its deadline).
