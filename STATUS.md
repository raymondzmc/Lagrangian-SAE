# Status

One line per test. Outcomes go in `reports/`.

| Test | State | Note |
|---|---|---|
| T1 controlled grid | running | 108 planned runs plus a supplement (8) and a follow-up to arm C (6), on rented RTX 4090s since 2026-11-12. Done so far: arm A at both budgets and three seeds, and the pilots that chose arm E's gain. No outcome yet. |
| T2 offline allocation | running | Its per-layer curves are being trained (TopK, layers 2 to 10, five budgets); the calculation follows. |
| T3 neuron-basis pilot | running | GPT-2: learned mask, untrained baselines and the two added controls done; the fixed-coefficient sweep and the re-allocated top-k are running. Interim: a clear gain at all three budgets (rule 3), 74% to 86% lower KL than uniform top-k. The repeat on Qwen2.5-0.5B has started with its pilots. |
| T4 reproduce a published miss | running | 22 runs of the baseline and the two top-k arms; three full-length candidates for each of two multiplier arms. The first arm's candidates are heading under their budget. The chosen arm's six runs follow. |
| T5 toy faithfulness | done | Negative: a floor on second-layer L0 recovers the two-step circuit in 2 of 10 seeds. `reports/2026-11-12-t5.md`. |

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
    control is "within 5 points", at how many budgets); the choices are in `t3.py`. So is
    the rule for "the fixed-coefficient sweep matches the multiplier" (within 5 points of
    improvement at the multiplier's sparsity), fixed before any fixed-coefficient run was read.
  - T1 follow-up to arm C: the plan names one run (A's bandwidth and no warm-up). Two more
    change one of the two at a time (`configs/t1-followup/`), one seed, both budgets.
    Launched once arm A was 0.13 of explained variance ahead of C on the first seed.
  - T4 differs from Cross-Layer TopK in scale and optimiser, for every arm alike (102M
    tokens, Adam at 5e-4; the reasons are in `t4.py`).
  - T4's multiplier arm was changed once, after one short pilot and before any full-length
    run: its budget now starts where the transcoder starts (half of all latents active)
    and falls by a constant factor per step over the first quarter, and its step is chosen
    among three full-length runs of one cell scored on the validation split
    (`t4_derive.py`). As first written (budget from 10 K, pilots of 5,000 steps) the
    multiplier passed 30,000 while L0 was still several times its target, because the
    thresholds can rise only by about the learning rate per step.
  - T4's reading rule left open what "off by" binds when an arm has several seeds, what
    "the spread across seeds" is, and which dead-latent count is meant; the choices are in
    `t4.py`, fixed before any full-length T4 run finished.
  - T1, arm D: the three coefficients derived from arm A's multiplier (half, once and twice
    its late value over k) all ended under the target, and the plan asks for values that
    bracket it. A fourth, `D-xlo`, is read off the line through the two finished runs
    nearest the target and aimed 10% past it (`derive.bracketing`), three seeds.
  - T1, arm C at seven lower coefficients (from 1/4 down to 1/2,048 of the base), one seed.
    Its explained variance was still rising as the coefficient fell, with L0 on target at
    all three of the plan's coefficients, and the reason is the base value: SAELens's
    default of 1 belongs with a reconstruction term hundreds to thousands of times larger
    than this arm's (summed squared error on activations not scaled to unit mean squared
    norm), and the Gemma Scope 2 paper states no coefficient. So arm C as first run
    over-weights its penalty, and "A beats C" on those runs says nothing about the recipe.
    The plan's arm C stays in the tables; the tuned baseline is the best extension run
    that is on target, and it gets the other two seeds once it is known.
  - T1 runs made after the frozen commit: five kinds of arm were run for 8 steps at the
    frozen commit and at the current one, and every logged number is identical.
  - T3, two controls added to the plan's after the learned mask's results were seen: the two
    top-k baselines with neurons ranked by magnitude times the norm of their output weights
    (`configs/t3-extra/`). Every control in the plan ranks neurons without regard to how
    much their output matters. The plan's rules are applied to the plan's controls; the
    outcome with the two added is printed beside it.
  - T3 on a second model, which the plan asks for if GPT-2 is promising. The plan names
    Gemma; its weights need a Hugging Face login and no login is put on a rented machine,
    so the model is Qwen2.5-0.5B (gated MLPs, 24 layers of 4,864 neurons). Runs are named
    `t3q-...`. Contexts of 256 tokens, 8 per step, 5,000 steps: its vocabulary of 151,936
    makes a longer batch's next-token distributions too large for a 24 GB GPU. Its token
    file is the GPT-2 file's first 43,000 rows tokenised again.
  - T4, a second multiplier arm (`J-dual-eq`), added while the first arm's three candidates
    were a third of the way through: all three were under their budget and falling, and
    with the multiplier at zero total L0 went from 100 to 82 in 1,200 steps while the
    reconstruction loss fell. The new arm's multiplier may turn negative and its penalty
    has no hinge, so the budget is held from below as well. Its candidate steps are 10,
    100 and 1,000. The multiplier has therefore had two designs and six candidate runs
    against the baseline's one published recipe at three coefficients; the T4 report says so.
  - T5: the post gives no hyperparameters and its tanh penalty did not give a sparse
    transcoder here; the first two arms use a ramped penalty on the L0 count, chosen on
    two seeds to reproduce what the post reports. The floors are the per-layer
    transcoders' median L0 over seeds, after a first version with means turned out to be
    unmeetable on sixteen inputs.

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
