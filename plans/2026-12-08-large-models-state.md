# Large models: state (8 Dec 2026, 23:36 UTC)

Plan: `2026-12-08-large-models.md`.

## Current step

Qwen3-14B fits an 80 GB card after three settings that change nothing trained (fused Adam step, lean probe, sliced
gradients): peak 69.2 GiB, 2.17 s an update. The seed-42 runs on Qwen3-14B are going out: two launched, four to
follow when the first has passed step 800 without diverging.

## Running

| Label | Machine | What | Launched (UTC) | Deadline | Price |
|---|---|---|---|---|---|
| `l14a` | 64837693, A100 SXM4 80 GB | `il14-joint-cut-track-…-K5120-s42` (the method, 128 a layer); training since 23:31 | 8 Dec 23:18 | 9 Dec 11:54 | $1.23 an hour |
| `l14b` | 64842202, A100 SXM4 80 GB | check, then `il14-cutoff-track-…-K5120-s42` | 8 Dec 23:35 | 9 Dec 06:33 | $1.29 an hour |

Collectors (detached): `logs/collect-l14a.log`, `logs/collect-l14b.log`. Each run takes about 4.3 hours start to
`final.json`; the deadlines allow 7 hours or more.

## Next three actions

1. At step 800 of `l14a` (about 00:15 UTC): count, multiplier, stability. If it has not diverged, launch `l14c`
   and `l14d` (the method and the cut-off at 64 a layer) and the two top-k runs.
2. Early read of every run at its step 400.
3. As runs land: digests, postmortems, tables; then the cluster hand-over.

## Money

Credit $50.69 at the start. Spent so far about $1.30 (the two checks and set-up). Planned: six runs at about $5.50.
