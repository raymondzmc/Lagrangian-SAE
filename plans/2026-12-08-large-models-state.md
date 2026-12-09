# Large models: state (9 Dec 2026, 03:55 UTC)

Plan: `2026-12-08-large-models.md`.

## Current step

Six machines. The recipe that holds on Qwen3-14B (2e-5, every update's gradient norm clipped at 10) is running at
128 and 64 a layer for the method and the tracked cut-off, seed 42. Qwen3-8B's first-round logs show the same
outlier updates and what follows them (two top-k runs at 3.9 and 5.0 nats for hundreds of updates, one collapse of
the method), so a Qwen3-8B pair at 128 a layer is running in the same stable recipe (clip at 10, the frozen model in
half precision, 3e-5) to check that the method is still the best arm there when every arm is clipped.

## Running

| Label | Machine | What | Started (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `l14a` | 64837693, A100 80 GB | Qwen3-14B, the method, 128 a layer | 02:12 | 11:54 | $1.23 an hour |
| `l14b` | 64842202, A100 80 GB | Qwen3-14B, the tracked cut-off, 128 a layer | 02:15 | 09:35 | $1.29 an hour |
| `l14c` | 64867176, A100 80 GB | Qwen3-14B, the method, 64 a layer (its second run is switched off: `SKIP_SECOND`) | 03:35 | 16:03 | $0.99 an hour |
| `l14d` | 64867559, A100 80 GB | Qwen3-14B, the tracked cut-off, 64 a layer (second run switched off) | 03:38 | 16:06 | $1.07 an hour |
| `l8b` | 64868537, A100 80 GB | Qwen3-8B, stable recipe, the tracked cut-off, 128 a layer | 03:48 | 09:45 | $1.43 an hour |
| `l8a` | 64869011, A100 80 GB (host charges $0.04 a GB) | Qwen3-8B, stable recipe, the method, 128 a layer | 03:53 | 09:49 | $1.13 an hour |

Collectors (detached): `logs/collect-<label>.log`. `l14c` and `l14d` will be "kept until the deadline" by their
collectors when their one run ends (the second expected file will be missing): fetch by hand, then destroy by hand,
or give them a top-k run if the money allows.

## Next three actions

1. About 04:55: the two 64-a-layer runs and the two Qwen3-8B runs at step 900 (stability; Qwen3-8B's seconds an
   update, to check its deadline).
2. About 07:15 to 07:45: the 128-a-layer pairs of both models land. Digests, postmortems, tables. `l14a`'s machine
   then runs the cluster's check (`scripts/cluster/run_day.sh check`) before it is destroyed.
3. About 08:50: Qwen3-14B's 64-a-layer pair. Then the report, the hand-over and the paper.

## Money

Credit $50.69 at the start, $37.89 at 03:49. The six machines cost $7.14 an hour together. Expected at 09:00 with
everything above done: about $7.50. No top-k run on Qwen3-14B unless that leaves $4.
