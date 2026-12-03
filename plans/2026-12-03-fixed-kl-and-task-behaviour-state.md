# Fixed-KL and task behaviour: state (updated 3 Dec 2026, 22:26 UTC)

Brief: `2026-12-03-fixed-kl-and-task-behaviour.md`. Log: `2026-12-03-fixed-kl-and-task-behaviour-log.md`. Re-read both after any break.

## Current step

Steps 1 to 3 done. Step 4 on Qwen3-0.6B done: the published bypass form is level with tuned top-k at 64 a layer
(validation 0.4277 against 0.4304, inside the noise line: it is the comparator there, no extra seeds) and 1.9% worse
at 128; the form without the bypass is 15.5% and 9.7% worse. Step 5 on Qwen3-0.6B done (all arms, all counts).
Step 6 started (attempt 1, target 0.4277; pass window: validation KL 0.419 to 0.436, 35.5 to 43.4 a layer).

## Running

- `fkp17a`, `fkp17b`: step 4 on Qwen3-1.7B (both forms at 64 and 128), then behaviour.
- `fkp06l`: the published bypass form at 160,000 contexts, then behaviour.
- `fkpr`: the probing repeat of the method at 1e-4 on Qwen3-1.7B at 64.
- `fkb17b`, `fkb17c`: behaviour of 20 Qwen3-1.7B arms (`fkb17a` done).
- `fkq1`: step 6, attempt 1 (100-step check, then the full run).

## Next three actions

1. Postmortems of step 4 on Qwen3-1.7B and of the 160,000-context run as they land; comparator reading.
2. Step 6: read attempt 1; up to three more attempts at the controller only.
3. Report sections and one-page summary, generated from runs/.

## Money

Cap $40. Credit $52.45 at the start, $39.89 now (running machines not yet charged in full).
