# Large models: state (9 Dec 2026, 07:15 UTC)

Plan: `2026-12-08-large-models.md`.

## Current step

Three results are in, two runs are training, one run was lost, and the cluster's script has passed its check.

- Qwen3-14B at 128 a layer, seed 42, test KL at exactly K: the method 0.5201, the tracked cut-off 0.5675 (the
  method 8.4% lower). Top-k not run.
- Qwen3-8B at 128 a layer, seed 42, stable recipe: the method 0.5390 (first recipe: 0.5370). The tracked cut-off's
  run was lost after its last training step and before scoring: its host restarted the container at 06:06:43 UTC
  (`l8b`, recorded as a bad host). Its training log is kept: training KL over the last 500 updates 0.580 against the
  method's 0.550 (5.2% lower for the method); in the first recipe the cut-off's was 0.564.
- The cluster's check (`scripts/cluster/run_day.sh check`) on a rented A100 80 GB: `CHECK OK il8` (peak 45.7 GiB),
  `CHECK OK il14` (peak 69.2 GiB), and the saving step failing as it must with no token on a rented machine.

The credit allows one more Qwen3-8B run and no Qwen3-14B run. It goes to the cell that collapsed in the cluster's
runs of 5 Dec: the method on Qwen3-8B at 64 a layer on seed 0, now with its cut-off tracked and the clip on. The
report of 8 Dec lists that as not known. It was chosen over a second run of the lost cut-off (its training curve is
known) and over top-k at 128 on seed 42 (top-k has been the weakest arm on every model).

## Running

| Label | Machine | What | Started (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `l14a` | 64837693, A100 80 GB | Short fit checks of the Qwen3-14B arms that have not run in full (top-k at 128; top-k, the method and the cut-off at 256), until about 07:45. **Destroy by hand after.** | 07:13 | 11:54 | $1.23 an hour |
| `l14c` | 64867176, A100 80 GB | Qwen3-14B, the method, 64 a layer, seed 42 (step 3,750 at 07:02) | 03:35 | 16:03 | $0.99 an hour |
| `l14d` | 64867559, A100 80 GB | Qwen3-14B, the tracked cut-off, 64 a layer, seed 42 (step 3,990 at 07:02) | 03:38 | 16:06 | $1.07 an hour |
| `l8a` | 64869011, A100 80 GB | Qwen3-8B, stable recipe, the method, 64 a layer, **seed 0** | 07:12 | 11:15 (moved from 09:51) | $1.13 an hour |

Collectors (detached): `logs/collect-<label>.log`. `l8a`'s fetches and destroys. `l14c` and `l14d` will be "kept
until the deadline" by their collectors when their one run ends (the second expected file will be missing): fetch
by hand, verify, destroy by hand. `l14a` has no collector.

Done and destroyed: `l14b` (Qwen3-14B cut-off at 128), `l8b` (dropped, see above), `l8c` (failed set-up, $0.11).

## Next three actions

1. About 07:45: read `logs/arms-check.log` on `l14a`, then destroy it and confirm the listing.
2. About 08:55: Qwen3-14B's 64-a-layer pair. Fetch, verify (`python scripts/improve_tables.py stable14`), digests,
   postmortems, destroy both by hand.
3. About 10:20: the seed-0 run. Then the report, the hand-over and the paper.

## Money

Credit $50.69 at the start, $13.83 at 07:05. The four machines cost $4.42 an hour together. Expected at the end
(about 10:30): about $5.
