# Status

One line per test. Outcomes go in `reports/`.

| Test | State | Note |
|---|---|---|
| T1 controlled grid | timed, not launched | Every kind of arm ran for a few steps on a rented RTX 4090 (13 of 13 pass) and six cut-short runs were timed there on 2026-11-12. Projection: 108 runs, 144 GPU-hours, \$47 to \$72 at \$0.33 to \$0.50 an hour (`scripts/estimate_cost.py`). Waiting for a go-ahead on that cost. |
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

- 2026-11-12, decided without the project lead (who had set the goal of finishing the
  week-1 assessment unattended), each before the runs it governs:
  - T2's per-layer numbers are trained again (TopK at layers 2, 4, 6, 8, 10 and five
    budgets, T1's settings); only TopK's curves, unless its predicted gain is near 5%.
  - T1 supplement, not in the plan: A, C, TopK and BatchTopK at both budgets, one seed,
    with the decoder bias started at the data mean (`configs/t1s/`). Reason: with the bias
    at zero, as in the paper's code, more than half of the latents were dead a fifth of
    the way through training in every arm that had got that far.
  - T3: a dropped neuron takes its mean activation instead of zero, and magnitude is
    measured from that mean (`src/lsae/experiments/t3.py` gives the measurement behind it).
    The zeroing variant is kept as one untrained arm.
  - T3's reading rule left three things open (what "in all three seeds" binds, when a
    control is "within 5 points", at how many budgets); the choices are in `t3.py`.

## Timing of 2026-11-12

Measured on one RTX 4090 (vast.ai, \$0.329 an hour), commit f9c52c5, with the timing configs
in `configs/timing/`. A full run is the fixed part plus 37,500 steps.

| Kind of arm | Steps timed | Fixed part, s | ms per step | Full run, h |
|---|---|---|---|---|
| A (also B, D, E and the A ablations) | 2,500 | 94 | 123 before latents can be dead, 131 after | 1.39 |
| C (Gemma Scope 2 recipe) | 400 | 96 | 123 | 1.39 |
| TopK | 2,500 | 95 | 109 | 1.17 |
| BatchTopK | 400 | 95 | 178 | 1.96 |
| tc-A (transcoder) | 400 | 96 | 121 | 1.37 |
| tc-TopK | 400 | 96 | 107 | 1.23 |

What the projection does not cover:

- The auxiliary loss was timed with 0.4% of latents dead (8 ms a step). A run in which many
  latents are dead pays more per step; how much is not measured.
- One machine. Another host with the same GPU can be faster or slower.
- Each rented machine adds about ten minutes before its first run (start-up, environment,
  token file).
- These runs last 7% of a full run or less, with a learning-rate schedule cut to match. Their
  losses and L0 are not results.

The same six runs took 194 ms a step for arm A before the activation reader was changed
(`src/lsae/data/activations.py`); those runs are kept under `runs/_tl_reader/`.
