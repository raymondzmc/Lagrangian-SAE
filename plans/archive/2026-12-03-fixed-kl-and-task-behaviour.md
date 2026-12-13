# Fixed-KL comparison and task behaviour for the learned neuron mask

Brief given by the lead author on 3 Dec 2026, saved verbatim. State: `2026-12-03-fixed-kl-and-task-behaviour-state.md`.
Round log: `2026-12-03-fixed-kl-and-task-behaviour-log.md`.

---

TASK: fixed-KL comparison and task behaviour for the learned neuron mask

Save this prompt first as plans/archive/2026-12-03-fixed-kl-and-task-behaviour.md,
keep a state file beside it (current step, what is running, next three
actions, money spent), and re-read both after any break. Commit and push
records after every step.

CONTEXT
The improvement loop is closed and its results are in
plans/archive/2026-11-27-improvement-loop-report.md. Three arms exist with kept
checkpoints on Qwen3-0.6B and Qwen3-1.7B at 32, 64, 128 and 256 neurons a
layer, three seeds:
- "the method": per-neuron thresholds in units of the layer's cut-off, all
  from 1, trained with the trained correction, a multiplier holding the count
  at K on average over tokens (the frozen form);
- "tracked cut-off": an untrained per-layer cut-off kept at K on average,
  with the trained correction;
- "top-k + trained correction (tuned)": our re-implementation, trained on KL
  only with Adam, same count at every token.
Three-seed test KL at 64 and 128 a layer: Qwen3-0.6B top-k 0.4310 / 0.3317,
cut-off 0.4012 / 0.3060, method 0.3632 / 0.2856. Qwen3-1.7B top-k 0.5632 /
0.4093, cut-off 0.5331 / 0.3727, method 0.4707 / 0.3537.
The method is frozen. Do not tune or change it in this task.

GOAL
1. State the result as "active neurons needed to reach a reference's KL",
   against (a) top-k + trained correction run as its paper describes and
   (b) public dictionaries.
2. Check that equal KL gives equal task behaviour.

RULES
- No approvals. Hard cap $40 for this task. Post one line with the planned
  cost before each launch. Destroy machines when their runs are verified.
- Choose everything on validation; report on test. Mask arms keep K on
  average; say so in every table.
- Noise lines: one seed 4.3% (Qwen3-0.6B) and 14% (Qwen3-1.7B); three-seed
  means 2.9% and 9.4%. Do not interpret smaller differences.
- A full-size check on one machine before every set of runs.
- Every training run gets a hypothesis with predictions before it and a
  postmortem after it. Inference sets get a log entry and generated tables.
- If the cap would be passed, drop step 6 first, then the 160,000-context
  run in step 4.

STEP 1. CHECKPOINTS (no spend)
State which checkpoint (Base or chat) our Qwen3 runs use, and which each
public dictionary below was trained on. If they differ, run the dictionary on
its own checkpoint, label the comparison "across checkpoints", and do not
train new arms without asking.

STEP 2. FIXED-KL TABLE FROM EXISTING RUNS (no GPU)
For a target KL, the neurons a layer each arm needs: interpolate on the
logarithm of the count between the three-seed test means at 32 to 256, and
give the range over seeds. Write "outside the counts run" where it is.
First targets: tuned top-k's KL at 64 and at 128 a layer on each model. My
own interpolation gives about 39 and 85 a layer for the method on Qwen3-0.6B
and 43 and 92 on Qwen3-1.7B; check these. Add the targets from steps 3 and 4
when they exist.

STEP 3. PUBLIC DICTIONARIES AS RELEASED (inference)
a. Transcoders (mwhanna, Qwen3-0.6B and Qwen3-1.7B): every MLP replaced at
   once, error term off. Report the measured active count per layer, KL, loss
   increase, top-1 agreement and per-layer reconstruction error, on our test
   rows.
b. SAE (Qwen-Scope, Qwen3-1.7B): one site at a time at 25%, 50% and 75%
   depth, no error term. Report measured active count, KL and loss increase.
   Label it a reference only: it replaces one site, our arms replace every
   MLP.

STEP 4. TOP-K + TRAINED CORRECTION AS PUBLISHED (training)
Re-implement Appendix A of Shabalin & Piotrowski (arXiv 2610.24521):
- top-k by absolute activation per token and layer; dropped neurons at zero;
- two forms: re-mixing matrix with offset; the same with the bypass;
  re-mixing from the identity;
- loss: per-layer reconstruction error plus KL to the original model, with
  the KL term rescaled each step to the size of the reconstruction term (the
  paper gives no formula; state exactly what you did);
- Muon for matrices, Adam for vectors; rate 1e-4; 200 warm-up steps; no
  decay. If Muon is not working within an hour, use Adam and say so.
- Same text, number of contexts and contexts per update as our standard runs.
Runs: both forms at 64 and 128 a layer, seed 42, both models; and the bypass
form at 160,000 contexts, 64 a layer, Qwen3-0.6B.
Reading: at each count the comparator "top-k + trained correction" is the
lower validation KL of this and our tuned baseline. If the published version
is lower by more than the one-seed noise line, run its seeds 0 and 1 and redo
the report's pass-rule table against it. List every difference from the
paper's recipe.

STEP 5. TASK BEHAVIOUR AND PER-TOKEN ANALYSIS (inference, kept checkpoints)
Arms: the three arms at all four counts, step 4's runs, step 3's transcoders.
- ARC-Easy, HellaSwag and an MMLU subset: accuracy, and agreement with the
  original model's answers. First confirm the unmasked model is at least 10
  points above chance; drop any benchmark where it is not.
- MIB's IOI and MCQA as behaviour: the share of the original logit difference
  kept with every MLP replaced.
- KL, loss increase and top-1 agreement on a second text no arm trained on.
- Per token on the test rows: the 50th, 90th and 99th percentile of KL, the
  share of tokens with top-1 agreement, and both by decile of the count the
  token received.
- Sparse probing of the method trained with the correction at 1e-4 on
  Qwen3-1.7B at 64 a layer (seed 42), same settings as the earlier probing.
Report every measure at equal count and at equal KL (interpolating each arm
between its counts). An arm is ahead only if ahead in every seed.

STEP 6. FIXED-KL PILOT (training; only after steps 2 and 5)
The frozen form on Qwen3-0.6B with the constraint turned round: minimise the
count subject to KL at or under a target, the multiplier acting on a running
average of the batch KL. Target: the comparator's validation KL at 64 a
layer. Up to four attempts at the controller, no other change.
Pass: validation KL within 2% of the target and the count within 10% of
step 2's interpolated count. If it passes and money remains: the 128 target,
seeds 0 and 1, then Qwen3-1.7B. If it fails: report it and keep step 2's
table.

DELIVERABLE
New sections in plans/archive/2026-11-27-improvement-loop-report.md, generated from
runs/: the fixed-KL table; the references' own numbers; task behaviour at
equal count and at equal KL; the per-token table; what differs from the
published recipe; cost. Then a summary of at most one page.
