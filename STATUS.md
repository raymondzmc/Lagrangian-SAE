# Status

One line per test. Outcomes go in `reports/`.

| Test | State | Note |
|---|---|---|
| T1 controlled grid | not started | Pipeline, 78 static configs and the CPU smoke test are ready. No GPU run yet: waiting on a timed run and a go-ahead on cost. |
| T2 offline allocation | blocked | Script and tests ready. It needs per-layer results, and the paper's are no longer used; new per-layer runs are not planned yet. |
| T3 neuron-basis pilot | not started | The mask is not implemented. |
| T4 reproduce a published miss | not started | The cross-layer transcoder is not implemented. |
| T5 toy faithfulness | not started | The toy model is not implemented. |

## Changes to the plan

Recorded here because the plan's files are not tracked in this repository.

- 2026-11-11, decided by the project lead before any run: all results obtained with the
  paper's code are set aside, and the W&B account that held its runs and checkpoints is
  deleted. Consequences for `experiments.md`:
  - T1's gate (reproduce 0.892, 0.860 and 0.841; re-score the original checkpoints)
    cannot be run and is dropped. The pipeline is instead checked by unit tests against
    the definitions and published sources.
  - Arm C-paper (the paper's JumpReLU baseline) is dropped with the old baseline code.
  - TopK and BatchTopK are no longer "as in the paper": they share the preprocessing of
    every other arm.
  - T2 can no longer take its numbers from the paper's runs.
