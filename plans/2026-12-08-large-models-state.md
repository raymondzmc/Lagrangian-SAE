# Large models: state (9 Dec 2026, 02:18 UTC)

Plan: `2026-12-08-large-models.md`.

## Current step

Third recipe on Qwen3-14B, both arms at 128 a layer restarted: the correction at 2e-5 and **every update's
gradient norm clipped at 10**. Without a clip the method broke at step 605 at 3e-5 and at steps 807 and 840 at 2e-5,
each time one update after a gradient 60 to 130 times the median; the baseline at 2e-5 had gradients of 1,483 and
713 at steps 857 and 859 when it was stopped. Four stopped runs have their logs and postmortems in `runs/`.

## Running

| Label | Machine | What | Started (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `l14a` | 64837693, A100 SXM4 80 GB | `il14-joint-cut-track-…-corr2e-05-clip10-K5120-s42` (the method, 128 a layer) | 9 Dec 02:12 | 11:54 | $1.23 an hour |
| `l14b` | 64842202, A100 SXM4 80 GB | `il14-cutoff-track-…-lr2e-05-clip10-K5120-s42` | 9 Dec 02:15 | 08:29 (to be moved to 09:30) | $1.29 an hour |

A run is about 4.9 hours start to `final.json`. Collectors (detached): `logs/collect-l14a.log`, `logs/collect-l14b.log`.

## Next three actions

1. At step 900 of `l14a` (about 03:35 UTC): has it passed steps 600 to 620 and 806 to 860 with no 50-step window
   above 2 nats? If so, move `l14b`'s deadline and launch the method and the cut-off at 64 a layer and the two top-k
   runs. If not: no further launch; think.
2. As runs land: digests, postmortems, tables; the cluster hand-over (scripts are in; the note for the co-author and
   the Qwen3-8B question are not).
3. The paper's large-model section.

## Money

Credit $50.69 at the start, $43.09 at 02:05. Spent about $8 on set-up, checks and four stopped runs. Six full runs
at about $6.20 would take the credit to about $5; one more failed recipe means fewer than six.
