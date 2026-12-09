# Large models: state (9 Dec 2026, 01:02 UTC)

Plan: `2026-12-08-large-models.md`.

## Current step

Qwen3-14B fits an 80 GB card (69 to 71 GiB, 2.1 to 2.2 s an update). At 3e-5 the method's run left 0.9 nats for 5.5 at
step 600 and stayed there for 200 updates; the tracked cut-off's run was hit at the same step (to 2.1 nats) and was
back at 1.05 by step 700. Both were stopped (logs kept: 964 and 746 steps) and started again at **2e-5**, the rate
every arm on this model now takes.

## Running

| Label | Machine | What | Started (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `l14a` | 64837693, A100 SXM4 80 GB | `il14-joint-cut-track-…-corr2e-05-K5120-s42` (the method, 128 a layer) | 9 Dec 00:46 | 11:54 | $1.23 an hour |
| `l14b` | 64842202, A100 SXM4 80 GB | `il14-cutoff-track-…-lr2e-05-K5120-s42` | 9 Dec 01:00 | 08:29 (moved from 06:33) | $1.29 an hour |

A run is about 4.9 hours start to `final.json` (3.0 of updates, 1.2 of the probe, 0.7 of scoring). Collectors
(detached): `logs/collect-l14a.log`, `logs/collect-l14b.log`.

## Next three actions

1. At step 900 of `l14a` (about 01:55 UTC): is 2e-5 stable (no 50-step window above 2 nats)? If so, launch the
   method and the cut-off at 64 a layer and the two top-k runs, each with a deadline of 7.5 hours.
2. Early read of each run at its step 400 and step 900.
3. As runs land: digests, postmortems, tables; then the cluster hand-over and the paper.

## Money

Credit $50.69 at the start. Spent so far about $5.20 (two checks, 1.6 and 1.3 machine-hours at 3e-5, set-up).
Planned: six runs at about $6.20 each.
