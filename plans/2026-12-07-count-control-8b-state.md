# Count control on Qwen3-8B: state (8 Dec 2026, 11:45 UTC)

Plan: `2026-12-07-count-control-8b.md`.

## Current step

One machine is alive (`rp8b`, 64697257). **A mistake of mine cost the first Qwen3-8B run its scoring:** I sized the
deadlines from training time (7.1 hours) and allowed 20 minutes for scoring; on this model the scoring after training
takes about 1.75 hours (the cluster's logs show 9.0 to 9.2 hours start to done). `rp8a` (64 a layer) finished its
5,000 steps and destroyed itself at 11:23 UTC before `final.json`. Its trained checkpoint (4.8 GB), `metrics.jsonl`
and `metrics.parquet` were fetched by the collector's alert at 10:47 and are on the laptop.

Rescue, in progress:

- `rp8b`'s deadline was moved to 13:55 UTC (the old timer's shell killed first, then its sleep; the new timer checked).
  Its own scoring (128 a layer) should end about 12:55.
- `rp8a`'s checkpoint is being uploaded to that machine; `after.sh` there scores it with
  `scripts/score_checkpoint.py` (the run's own scoring functions: the scale solved on the same validation rows, the
  same test rows; a test holds it to a finished run's numbers) as soon as the 128 run's process is gone.
- Both collectors were stopped (by PID); results are fetched by hand and the machine destroyed by hand, at 13:45 at
  the latest whatever has finished.

What the lost run's own logs already show (64 a layer, seed 42; probe batch of 4 held-out contexts, the same for every
arm; not the test number): count over the last 500 steps 1.001 K, multiplier peak 1.7, mean threshold 1.04; probe KL
at exactly K 0.5765 against the tracked cut-off's 0.6088, top-k's 0.6439 and the method's 0.6442; training KL over
the last 500 updates 0.6448 against 0.6917, 0.7271 and 0.7546.

## Running

| Label | Machine | What | Launched (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `rp8b` | 64697257, A100 80 GB | scoring of the 128-a-layer run, then scoring of the 64-a-layer checkpoint | 8 Dec 03:42 | 13:55 | $1.05 an hour |

## Next three actions

1. Fetch the 128 run when `final.json` appears; verify it.
2. Fetch `score.json` of the 64 run; destroy the machine (by 13:45 at the latest); check the listing and the credit.
3. Digests, postmortems, `python scripts/improve_tables.py repair`, the report, the log, the paper.

## Money

Credit $20.46 at the start, $2.96 at 11:33. `rps` $1.04, `rp8a` $8.00 (ran to its deadline), `rp8b` $8.20 so far.
Expected at the end: $0.6 to $0.9 left.
