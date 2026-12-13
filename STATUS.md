# Status

One line per test. Outcomes go in `reports/`.

| Test | State | Note |
|---|---|---|
| T1 controlled grid | done | The reconstruction gain does not hold: a fixed hinge, a linear penalty and the uncapped update match the paper's method, BatchTopK beats it, and its own calibration step hurts it. Formally mixed by the plan's rules. `reports/archive/2026-11-12-t1.md` |
| T2 offline allocation | done | Predicted gain of a global budget 4.9% to 5.7% of summed error (7.8% to 10.4% weighted by model loss): a supporting section. `reports/archive/2026-11-12-t2.md` |
| T3 neuron-basis pilot | done | A clear gain (rule 3) on GPT-2 small and on Qwen2.5-0.5B: learned thresholds lower KL against uniform top-k by 74% to 86% and by 41% to 61%. A fixed coefficient matches the multiplier at equal sparsity. `reports/archive/2026-11-12-t3.md` |
| T4 reproduce a published miss | done | Mixed: the JumpReLU baseline ends 3% to 27% over its target depending on coefficient and budget, the multiplier within 0.8%; cross-layer TopK is on target at equal or lower error. `reports/archive/2026-11-12-t4.md` |
| T5 toy faithfulness | done | Negative: a floor on second-layer L0 recovers the two-step circuit in 2 of 10 seeds. `reports/archive/2026-11-12-t5.md` |
| Threshold controller, free gate under KL, cross-layer gate (plan of 2026-11-14) | done | One threshold held by dual ascent ties BatchTopK at every batch size, budget and scale tried (Pythia-70M, GPT-2 small, cross-layer transcoder) and ships within 0.9% of k. Per-latent thresholds after a BatchTopK start are ahead by 0.0005 to 0.0048, past a margin once. The free gate under a KL fine-tune fails its rule (3b), so 4c and 5b were not run. Cross-layer: the "one gate" claim is not made, since one threshold calibrated after training also deploys BatchTopK without loss; the paper's per-latent estimate is what misses. `reports/archive/2026-11-16-threshold-plan-results.md` |
| Dead latents and the warm start's lead (plan of 2026-11-16) | paused | Pilots done: a 0.5M-token window at 1/8 removes BatchTopK's dead latents at k = 16 and lifts it past the untuned warm start; at k = 256 it halves them with almost no gain, since the auxiliary loss reaches under 3% of them. The comparison (wave 2) was lost with its machines, and the plan is $6.10 over its $22 cap; a rerun needs a go-ahead. `reports/archive/2026-11-17-dead-latents-interim.md` |
| A sparsity budget for the neuron basis: ICML 2027 gates (plan of 2026-11-17) | gates read; route ICML 2027; waiting for the cluster | Gate 0: no stop. Gate 1 **passes** (GPT-2 small at every budget, Qwen2.5-0.5B at 2% to 10%). Gate 2: no stop; price read mixed (contribution 2 cut). Gate 3 **unresolved** (+57% at 5%, −133% at 30% on Qwen2.5-1.5B). Gate 4: pilot yes, stopped there by the lead author. A trained correction on top-k beats every mask. Final code review done, its fixes committed and reports corrected. Final matrix, rented part: gate 2's reading holds on Qwen2.5-0.5B; the price read is mixed on all three models (`reports/archive/2026-11-19-final-matrix-qwen.md`). Drift check (20 Nov, one seed): rate 0.01 turns the Qwen2.5-0.5B 30% loss into a 25% lead over `L-pct` (gap closed, preliminary); joint correction test: the correction stays a competitor (beats at GPT-2 5%, level at Qwen 5%) (`reports/archive/2026-11-20-drift-and-joint.md`). Drift diagnosis (21 Nov, one seed): the high-share drift on Qwen is noise in the per-neuron signal, about 14 times fewer tokens of signal a step than GPT-2 (256-token contexts, fewer tokens near each threshold); four times the batch or rate 0.01 removes it (`reports/archive/2026-11-21-drift-diagnosis.md`). Rate choice and fair test (24 Nov): with the rate chosen per cell on validation the mask is ahead of every untrained mask in all twelve cells, by 14% to 25% from 30% on Qwen (not a lead: the high-share limit stays); the joint arm is 14.0% under tuned top-k with the correction at Qwen 30%, one point short of beating it; the correction had been undertuned (`reports/archive/2026-11-24-rate-choice-and-fair-test.md`). Next: Gemma-2-2B and the frozen-commit reruns on the co-author cluster (date to come); full draft in `paper/draft.md`. `reports/archive/2026-11-18-decision.md` |
| Five checks before stage B and stage C (lead author, 2026-11-25) | done; stages B and C on hold for the lead author | At Qwen2.5-0.5B 30% the mask and the tuned correction are level (KL 0.114 against 0.106, neither beats; role transfer 0.149 against 0.147). The re-mixing is a low-rank change of directions, not a bias and rescale (trained offset + scalar on top-k: 1.78 and 2.51 times re-mixing-only). A per-prompt attribution baseline is ahead of the task-trained mask on MIB IOI at every size. Noise and starved thresholds do not separate the failing cell from healthy ones. $4.62 of $13. `reports/archive/2026-11-25-five-checks.md` |
| Qwen3-0.6B and Qwen3-1.7B: four methods at 1%, 5%, 10%, 30%; sparse probing (lead author, 2026-11-25) | done | The learned mask alone is beaten by top-k with the tuned correction at 1%, 5% and 10% on both models and is ahead at 30% (beats on Qwen3-1.7B, 21.5% lower; neither on Qwen3-0.6B, 9.4% lower). Thresholds and correction together beat the correction at 30% on both and are level below. Sparse probing on 113 datasets: no sparse model probes better than the unmasked one; the mask is ahead of top-k alone at the same share. $57.95 by the ledger ($61.33 of credit) of $150. `reports/archive/2026-11-26-qwen3.md` |
| Small-scale screen (not in the plan) | done | Three ways to keep the Lagrangian formulation match BatchTopK on a Pythia-70M testbed (three seeds, 38M tokens); none beats it by the margin. Best: BatchTopK warm start, then thresholds under the multiplier, kernel 0.03 (+0.001 to +0.0016 explained variance). `reports/archive/2026-11-13-screen.md` |

Week-1 decision: `reports/archive/2026-11-12-week1-decision.md`. The outcomes select the
neuron-basis branch; the report recommends one test at 2B to 4B scale before choosing a
venue. The lead author decides. Spent on vast.ai: $376.60 of $467.41 ($184.77 in week 1, $1.83 on the
screen and its two addenda, $69.89 on the plan of 2026-11-14, $28.10 on the plan of 2026-11-16, of which
$16.94 bought nothing, $67.84 on the plan of 2026-11-17: $52.10 through gate 3 and the final review's reruns, $10.68 on the final matrix's rented part, $5.06 on the drift check and the joint correction test, $5.37 on the drift diagnosis, $18.80 on the rate choice and the fair correction test); credit $90.81; no machine is running (checked 2026-11-24 01:25 UTC).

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
  - 2026-11-12, 18:30 UTC, after the lead author said to stop experiments that were
    obviously unfruitful: ten machines were destroyed mid-queue (T1's transcoder arm C,
    three transcoder TopK runs just started, one arm-C coefficient far off target). The
    planned other two seeds of the tuned arm C were not launched.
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
- 2026-11-12 and 13, asked for by the lead author after T1: a small-scale screen of ways to
  keep the Lagrangian formulation (`src/lsae/experiments/screen.py`). Run on the laptop and,
  for its three-seed stage, on two rented RTX 4090s on the lead author's word ("Just do
  that, stop it and rent some cheap GPUs", after an estimate of at most 3 GPU-hours and a
  cap of $3; it cost $1.22). The screen's own departures from its reading rule are listed in
  its report, section 5.

## The plan of 2026-11-14: deviations

The plan is `plans/archive/2026-11-14-threshold-controller-and-free-gate.md`, as received. The lead author approved its
spending on 2026-11-14 ("All stages, plan's caps": $15 Pythia, $40 T1 scale, $45 cross-layer, each stage's estimate
posted before it is launched). What was decided without the lead author, each before the runs it governs:

- Stage 1 is "reads, no training", but no rented-GPU run of the screen or the sweep kept a checkpoint, and neither
  did T1's BatchTopK runs or any T4 run. The reads that need a trained dictionary (the cut's noise, the elasticity,
  the price per latent) are made on stage 2's own runs. For that, stage 2 also trains BatchTopK again in all six
  cells and the warm start at 32 contexts: 24 runs beyond the plan's 78.
- The elasticity at T1's scale is not read in stage 1 (no BatchTopK checkpoint at that scale); stage 4a logs it.
- Stage 2: the gain (0.2) and the two memories (0.99) are per optimiser step at every batch size, as the plan
  states them; the hand-over is 10% of the steps. Lengths the older arms state per step keep their length in
  tokens, as in the sweep.
- "Within both margins" is read on the mean paired difference; "a lead" needs every seed past the margin. All
  comparisons are on count-matched scores (the gate's common scale solved on 2,000 validation contexts); "realised
  L0 within 1% of k" is read as a condition on the new controller's L0 as trained, in every seed. The reading is
  written out in `src/lsae/experiments/controller.py`.
- The label of a count's trace (ringing, one-sided early excursion, clean) had no definition; one is in the same
  file, fixed after seeing five logged rows of one run.
- KL at evaluation is averaged over every replaced position, the last included (which has no next-token loss).
- Fresh contexts for the fine-tunes did not exist: every row of both token files is train, validation or test
  for some run. 70,000 further rows of the same OpenWebText stream were built on a rented machine (the first
  303,000 rows of that build were checked to hash to T1's file) and tokenised for Pythia. The two Pythia files were
  put end to end on the laptop, which is a file copy; everything else ran on rented machines.
- The price per latent is read on 8,000 of the new contexts (1.0M tokens): the base runs' own held-out rows hold
  0.76M, under the plan's 1M.
- Stage 3b's learning rate: the plan says "picked per arm ... on seed 0 at k = 64" without saying by what. By the
  lowest count-matched loss increase on the validation rows; the rate picked at k = 64 is used at k = 16.
- "Decoder-projection score (2508.16560)": the paper's first version defines the Nth decoder projection score and
  its later versions replace it by the decoder pairwise cosine similarity. Both are reported.
- Sparse probing is a small implementation of SAEBench's procedure on two public sets (AG News, Bias in Bios), not
  SAEBench itself.
- Stage 4b's tanh-penalty JumpReLU follows the published recipe except where this pipeline differs (unit-norm
  decoder rows, T1's optimiser as the plan asks); its four coefficients are a guess made before any run
  (`src/lsae/experiments/scale.py`).
- Stage 5: "the published per-latent estimate" averages each latent's smallest surviving activation over training
  batches; the paper does not say which, and the last tenth of training is used. The loss "with all layers
  replaced" replaces every MLP's output by its reconstruction from the clean run's inputs; the reconstructions are
  not fed forward, because a gate that selects across layers cannot be applied layer by layer.
- `scripts/fleet.py status` counted finished runs in a window of the log and stopped short on long queues; it now
  reads every line.
- Stage 2 failed at 8 and 32 contexts and the plan's one retry (an adaptive hand-over) was not run: the miss is the
  scatter of the last threshold, which a different hand-over does not touch (report, section 3). Instead, with
  nothing trained again, the finished runs were scored once more with the threshold's running mean; that is in the
  report as a diagnostic and changes no verdict. Which retry to spend is left to the lead author.
- 2026-11-15, decided by the lead author on seeing stage 2 (their words): "Re-score quality at the averaged
  threshold if EV and loss were measured at a re-solved scalar instead. The rule should be passed with the threshold
  you will ship. Check the sign of the misses in the 8 runs. [...] Fix one averaging rule now (for example, the mean
  of log theta over the last 5% of steps) and use it in every later stage. Report as-trained and averaged L0 side
  by side." Done as follows: the threshold that ships is the geometric mean of the threshold over the last 5% of
  training steps, for the global threshold, the hybrid gate's common scale and the cross-layer threshold alike;
  stage 2's rule is read at that threshold against BatchTopK as it ships (`controller.rule_shipped`); the 8- and
  32-context runs are scored again from their checkpoints and logs, and the six 128-context runs, whose checkpoints
  were not kept, are trained again keeping the average themselves (`configs/controller-averaged/`).
- Stages 3 to 5, 2026-11-15 and 16. The hybrid-gate pilots first failed on a fault in the code that loads a base
  checkpoint (fixed, rerun). Stage 5's scoring of BatchTopK under its inference gates ran out of memory on all six
  machines and the machines were destroyed before that was noticed; the six cross-layer BatchTopK runs were trained
  again after the scoring had passed a full-size check (about $12; the first runs are in `runs/_superseded/s5-first`
  and their training-time scores are reproduced to four decimals). Four rented machines were dropped and replaced.
  Every arm's fine-tune pilot chose the largest learning rate of the plan's set; the set was not extended. 4c and
  5b were not run, as the plan says when 3b fails.
