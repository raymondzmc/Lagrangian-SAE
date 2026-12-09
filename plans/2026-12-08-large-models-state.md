# Large models: state (9 Dec 2026, 03:40 UTC)

Plan: `2026-12-08-large-models.md`.

## Current step

The recipe for Qwen3-14B holds: the correction at 2e-5 and every update's gradient norm clipped at 10, every arm.
Both clipped runs at 128 a layer passed steps 600 to 900, where the unclipped ones broke, with no 50-step window
above 0.95 nats (raw gradient norms up to 126 and 364 at those steps, clipped). The other four seed-42 runs are out.

## Running

| Label | Machine | What | Started (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `l14a` | 64837693, A100 SXM4 80 GB | the method, 128 a layer (`…-corr2e-05-clip10-K5120-s42`) | 02:12 | 11:54 | $1.23 an hour |
| `l14b` | 64842202, A100 SXM4 80 GB | the tracked cut-off, 128 a layer | 02:15 | 09:35 | $1.29 an hour |
| `l14c` | 64867176, A100 SXM4 80 GB | the method, 64 a layer; then top-k, 64 a layer | 03:35 | 16:03 | $0.99 an hour |
| `l14d` | 64867559, A100 80 GB PCIe | the tracked cut-off, 64 a layer; then top-k, 128 a layer | 03:38 | 16:06 | $1.07 an hour |

A run is about 4.9 hours start to `final.json`. `l14c` and `l14d` run two each, one after the other (cheaper than a
third and fourth machine at tonight's prices); a file `SKIP_SECOND` in the machine's work folder stops the second.
Collectors (detached): `logs/collect-l14{a,b,c,d}.log`; they fetch when a machine's whole list is done, so the first
run of `l14c` and `l14d` is fetched by hand when it lands.

## Next three actions

1. Early read of `l14c` and `l14d` at step 900 (about 04:55 UTC).
2. About 07:10: `l14a` and `l14b` finish (the 128-a-layer pair). Digests, postmortems, `improve_tables.py large14`.
   `l14a`'s machine is then used for a 45-minute test of the cluster's check (`scripts/cluster/run_day.sh check`)
   before it is destroyed.
3. About 08:50: the 64-a-layer pair. About 14:00: the two top-k runs.

## Money

Credit $50.69 at the start, $39.02 at 03:38. Expected at the end of the six runs: about $7.
