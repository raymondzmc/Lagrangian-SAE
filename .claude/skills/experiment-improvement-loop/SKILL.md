---
name: experiment-improvement-loop
description: Use when improving a training method against a baseline over many rounds: hypothesis-first runs, readable run digests, a postmortem before every decision, and a run index.
---

# Experiment improvement loop

A procedure for improving a method round by round without fooling yourself. Each round starts from a diagnosis, each run states its predictions first, and no decision is made before a postmortem. Keep what is shown to work; drop what is not.

## Before you start

You need a brief in `plans/` (for example `plans/archive/2026-11-27-improvement-loop.md`). If the user has not given one, ask for it. The brief supplies what this skill does not:

- the goal and the baseline to beat
- where things stand, with numbers
- the fixed rules: how runs are scored, what "beats" means, what "done" means
- starting leads
- which model to start on and when to scale up
- the budget: total cap and the cost above which a round needs approval

If the brief lacks a scoring rule, a definition of done or a budget, stop and ask. Do not invent them.

Changes to the brief arrive as dated amendments appended to the same file. Where an amendment and the original text disagree, the latest amendment wins.

## Keeping your place

Your context will be compacted or lost during a long loop. Nothing that matters may live only in your context.

- Keep `plans/<brief-name>-state.md` up to date. It holds, in under 40 lines: the current round and its purpose; what is running and on which machines; what is waiting for a postmortem; the next three actions; the rules currently in force that differ from this skill (for example "no approvals, cap $X"); money spent and the cap.
- Update the state file before launching anything, after every postmortem, and before any step that will take a long time.
- At the start of every session, after any compaction, and whenever you are unsure what you were doing, re-read in this order: the brief including all amendments, the state file, `runs/INDEX.md`, the last round in the round log, `runs/SCHEMA.md`. Then continue from the state file's next action.
- If your memory and the files disagree, the files are right.
- Commit and push the state file with the other records.

## Rules that always hold

1. Choose everything on validation data. Never choose anything on test data.
2. Fair baseline: whatever the new method gets, the baseline gets too (same steps, same size of tuning grid, same warm starts where they apply, same loss). Re-run the baseline whenever these change. A win over an under-tuned baseline does not count.
3. Report the number of trained parameters for every arm.
4. Do not change the scoring rule, the pass rule or the definition of done during the work. If one looks wrong, say so and ask.

## Check the training set-up first

Before comparing any two arms, and again whenever the model, batch, data or training length changes:

1. **Noise.** Run the baseline twice with only the seed changed, and twice with only the data order changed. Until means over several seeds exist, a single-seed difference under three times this spread is "not distinguishable". For means over three seeds, use twice the spread.
2. **Convergence.** Log the validation metric against tokens seen. A run still improving at the end is "under-trained" and cannot decide a comparison. A plateau is not proof of convergence: check it against a second learning rate.
3. **Batch size.** If gradients look noisy, do not guess a batch size. Train the baseline at two accumulation levels with the same total tokens and choose by the validation metric and cost. Gradient agreement between half-batches is a diagnostic, not a criterion; do not use sign agreement.
4. **Matched comparison.** Compare arms at matched tokens along the whole training curve, and state each arm's final slope.

Never interpret a difference smaller than the noise. When a set-up check changes what an earlier round can support, go back and mark those results as unconfirmed in the round log.

## Each round

1. **Diagnose before you modify.** Start from measurements on existing or cheap runs, not from a new method. Look at training dynamics in detail: what moves, when it stops moving, where gradients go, and which part of the model carries the output.
2. **Write at least three competing explanations** from different families (optimisation, what the model class can express, the loss, the scoring). For each, state what you would observe if it were true and if it were not.
3. **Run the cheapest experiment that separates them.** One seed on the smallest model for exploration; several seeds only to confirm.
4. **Postmortem every run** (below) before deciding anything.
5. **Keep a change only if** it has a measured mechanism in its postmortem and passes on validation. Record negative results with the same care as positive ones.
6. **Log the round** in `plans/<brief-name>-log.md`: hypotheses, experiment, result, decision, cost.
7. **Cross-run review** at the end of the round (below).

## Logging

Three layers. Read the second and query the first; never open raw logs.

### Raw: `runs/<id>/metrics.parquet`

For scripts only. Log every 50 steps (every 10 for the first 500) on one fixed probe batch of held-out sequences shared by all runs (not test data). Save checkpoints at log-spaced steps. Keep overhead under 10% of step time.

Record at least: each loss term; validation metric; the constraint or budget quantity and its controller state; for each group of trained parameters, its movement from the start, gradient size and update-to-weight ratio; per-layer contribution to the output and per-layer damage; overlap of any selected set with the baseline's set and with the previous checkpoint. The brief may add quantities.

### Digest: `runs/<id>/digest.md`

What you read. Generated by `scripts/digest.py` straight after the run. Same sections in the same order for every run, at most 150 lines:

- a. Header: run id, parent run, git commit, model, setting, seed, the change from the parent in one plain sentence, and the exact config diff
- b. Hypothesis and predictions, copied from `runs/<id>/hypothesis.md`
- c. Health flags, each yes/no with the number behind it: constraint met; NaN or spike; still improving at the end; train-validation gap
- d. Key numbers: this run beside the tuned baseline and the previous best, with the difference in percent
- e. Timeline: events found by fixed rules in the script, one per line with its step, in order (best validation value; controller settled; each parameter group stopped moving; spikes above three standard deviations)
- f. Trajectory: about 12 log-spaced steps by the 8 most important quantities
- g. Per layer: one row per layer with final values
- h. Anomalies: anything the script's rules flag, one line each

Writing rules for the digest:

- Full names, no abbreviations.
- Every column states its unit and which direction is better.
- Shares as fractions from 0 to 1; three significant figures.
- No per-unit arrays; describe a distribution by five quantiles.
- Layers numbered from 0 in every table.
- Save plots as PNG in `runs/<id>/plots/`, but every conclusion must be readable from the tables alone.

The timeline must come from fixed rules in the script, not from your reading of the curves.

### Query tool: `scripts/logq.py`

For anything the digest does not show:

    logq.py --run <id> --metric <name> --layers 20-27 --steps 0-600

Returns at most 40 rows, down-sampled if needed, in the digest's naming and units.

### Glossary: `runs/SCHEMA.md`

One line per logged quantity: name, plain definition, unit, typical range, which direction is better. Update it whenever a quantity is added.

### Index: `runs/INDEX.md`

One line per run: id, parent, the change in one phrase, validation value, difference from the tuned baseline, verdict, link to the postmortem. Append after every postmortem. This is your memory across sessions: read it before proposing an experiment, so nothing is tried twice.

### Check

`scripts/digest.py` must include a test that re-computes three digest numbers from the raw file and fails loudly if they differ.

### Keep the files safe

Rented machines disappear. After every run, commit and push `digest.md`, `hypothesis.md`, `postmortem.md`, plots, `runs/SCHEMA.md`, `runs/INDEX.md`, the round log and the state file. Copy `metrics.parquet` off the machine. Do not commit checkpoints.

If `scripts/digest.py`, `scripts/logq.py`, `runs/SCHEMA.md` or `runs/INDEX.md` do not exist yet, build them first and test them on one existing run.

## Postmortem

Before the run, write `runs/<id>/hypothesis.md`: the hypothesis and what it predicts for the logged quantities.

After the run, read `runs/<id>/digest.md`, then write `runs/<id>/postmortem.md` in this order:

1. Health: constraint met; NaNs or spikes; still improving at the end (slope over the last 10% of steps); train against validation gap. Flag "under-trained" where it applies.
2. Timeline: which events happened, and which happened first. Order of events is evidence about cause.
3. Comparison: the run on the same axes as the tuned baseline and the previous best. Find the step and the layer where the curves separate.
4. Predictions: each one confirmed, refuted or not measured.
5. Where the gap comes from: by layer, by token type, by position.
6. Surprises: anything unexpected, even if unrelated to the hypothesis. Each becomes a candidate for the next round.
7. Verdict: keep, discard or inconclusive, with the next experiment.

Rules:

- Write sections 1 to 6 before looking at the final test number.
- Every claim cites a digest line or a `logq.py` result, with run id and step. Mark each statement as observed or inferred.
- Never conclude from the final number alone.
- Give a verdict only at matched tokens, with both arms' final slopes stated, and only for differences larger than the noise.
- A postmortem needs no GPU time. Never skip one to save cost or time, including when working without approvals.

## Cross-run review

At the end of every round, build one table of all runs so far against the key diagnostics. Look for what failed runs share and what the kept changes share. Update the list of untested assumptions. Put the table in the round log.

## Avoiding traps

- After two failed rounds in one family of ideas, switch family.
- Every third round, re-read the index and the round log and list which assumptions have never been tested, including the assumption that the goal is reachable.
- Do not explain a null result away. If two explanations both fit, design the run that separates them.
- One change per run, unless the run is a deliberate confirmation of a kept set.
- If the evidence points away from the brief's leads, follow the evidence and say so.

## Complexity

Prefer the smallest change the diagnosis supports. Do not add modules, losses or schedules to see what happens. Before declaring a method final, run a remove-one ablation of every kept component and drop any that does not pay for itself.

## Scaling up

Move to the next model only when the method passes on the current one under the brief's rule. If it works on the smaller model and fails on the larger, diagnose the difference; do not tune it away.

## Budget and stopping

The brief sets the cap and says whether approval is needed. Follow the brief; the defaults below apply only where it is silent.

**If the brief says not to wait for approval:**

- Do not ask or wait at any point. Plan each round, post one line with its planned cost, launch it, write the postmortems, and move to the next round. The line is a notice, not a request.
- Check the account balance before each launch. If a round would take spending past the cap, shrink the round to fit; if nothing useful fits, stop and report.
- "Three families tested without progress" does not end the loop. Post the cross-run review and continue with the next family.
- The loop ends only when the method is done as the brief defines it, or the cap is reached.

**Otherwise (default):** quote the cost and wait for approval before any round above the brief's per-round figure. Stop and report when the method is done, when the cap is reached, or when three different families have been tested without progress.

**Always:**

- Shut machines down as soon as their runs finish. Never leave one idle.
- If a run fails twice for the same reason, stop retrying it, write the postmortem, and carry on with the rest of the round.
- You may not change the scoring rule, the pass rule or the definition of done, with or without approval. If one looks wrong, say so in the log and keep working under the current rule.
- When the loop ends without the method being done, report the best method, where it stands, and what the diagnosis showed. Do not present a partial result as done.

## Final report

- one table of every arm at every setting on every model, with trained parameters and seeds
- the method in ten lines
- one paragraph on the mechanism, with the measurement that supports it
- the remove-one ablation
- the cross-run table and links to every postmortem
- the round log and total cost
