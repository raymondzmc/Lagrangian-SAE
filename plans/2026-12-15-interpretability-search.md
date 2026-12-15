# Interpretability of the kept neurons: a registered search

15 December 2026. This file is committed before the first run it governs. A change to it is its own commit, made
before the results it governs are looked at, and named in the ledger (`2026-12-15-interpretability-search-ledger.md`).

## Question

Every result so far is a trade-off between neuron count and KL. Is there a published measure of interpretability on
which the method is ahead of the baselines? The literature the measures come from is in
`Output-centric neuron explanation methods.md` and `archive/sound-evaluation-methods-2026.md`.

A search for "a measure where we win" is metric shopping unless it is built against that. Hence: a closed list of
measures, a screen on one split, at most three confirmations on data the screen never touched, two-sided tests with the
predicted sign written first, and every measure reported whatever it shows.

## What a result can and cannot say

Every arm uses the same frozen neurons, so no test can show "more interpretable neurons". The arms differ in which
firings they keep and how often they keep each neuron. The claims a result can support:

| Result | Claim |
|---|---|
| A judged score ahead at equal KL, against top-k and the tracked cut-off | The firings the method keeps are easier to describe by that measure |
| A score that belongs to the neuron, ahead when weighted by usage | The method moves budget towards neurons with more describable outputs |
| Smaller circuits at equal faithfulness and equal KL | Task circuits read from the sparse model need fewer neurons |
| Per-firing causal weight ahead | The budget goes to firings that matter more. This is the mechanism of the KL gain, not interpretability |
| Anything the tracked cut-off ties | The gain belongs to thresholding with a variable count, not to the learned thresholds |
| Level within the margin at equal KL (the fallback, registered below) | At the same fidelity there are fewer units to read and none is harder to read |

## Fixed for every measure

- **Nothing is trained to favour a measure.** Arms are the paper's recipes. New training is limited to baselines whose
  checkpoints were lost with the rented machines.
- **Arms.** The method; top-k + correction; the tracked cut-off + correction; M2 (top-k with the rank-1 term);
  M3 (C) (band + correction, one seed). Top-k and the tracked cut-off carry the confirmatory tests. M2 selects exactly
  as top-k does, so top-k against M2 is the noise floor. M3 (C) is descriptive.
- **Equal count.** Every arm at 64 and at 128 neurons a layer, set to the count exactly as `scripts/behaviour.py` does.
  Descriptive.
- **Equal KL.** The baseline at 128 a layer against the method's 128 checkpoint with every threshold multiplied by one
  common factor, solved by bisection on validation rows (40,000 to 41,000) so that its validation KL equals the
  baseline's. No training; the match is exact by construction and is checked on the test rows. It is conservative for
  the method (a model trained at the lower count would need fewer neurons). Confirmatory.
- **Unit.** (layer, neuron, sign of the deviation from the mean), fixed before any arm is read.
- **Sample.** Usage of every unit in every arm is counted on the split's text (a census). One pool is drawn once per
  split, with probability proportional to the mean usage across arms and stratified by layer; the same units are scored
  in every arm. Units alive in one arm only are analysed apart and the attrition is reported. Tokens are sampled
  uniformly.
- **Estimates, always all of them.** Weighted by usage (the unit behind a random kept firing); uniform over units; with
  fixed layer weights; without the top 1% of units by usage; by decile of the unit's keep rate; the effective number of
  units.
- **Statistics.** Differences are paired by unit. Bootstrap over units within layer strata (never over firings). A
  unit's score is averaged over seeds within an arm; per-seed signs are reported apart. Models are analysed apart.
- **Validity gate, before any arm is compared.** The measure must put a random mask of the same count below top-k (for
  measures on the unmodified model also an inverse mask last), and show no difference beyond its interval between top-k
  and M2 (or two seeds of top-k). A measure that fails is reported as "cannot see a difference" and goes no further.
- **Splits.** No run used here trained on rows past 43,000 of the token file.
  - Discovery: Qwen3-0.6B, seed 42, pool D, rows 43,000 to 49,000 (explanations and scores from different rows).
  - Confirmation: Qwen3-1.7B, seeds 42, 0 and 1 (primary, the only independent replicate) and Qwen3-0.6B, seeds 0 and 1,
    with a pool disjoint from D (secondary); rows 50,000 to 56,000. Both must agree in sign.
- **Judges.** Claude Sonnet 5.5 writes explanations and Claude Haiku 5.5 scores them, blind to the arm, with a fixed
  number of examples per unit and the unit's own dropped firings among the negatives. Every judged score is reported as
  its margin over the same score with explanations shuffled between units. At confirmation an open model on Fir scores
  as well and must agree in sign.

## The closed list

Predicted sign is for the method against top-k / against the tracked cut-off at equal KL; "+" is ahead, "0" level.

| Id | What is computed | Where | Predicted | Role |
|---|---|---|---|---|
| C1 | Agreement between seeds: rank correlation of thresholds; overlap of kept sets on the same tokens; correlation of usage | each arm | − / 0 | Descriptive; gate for per-unit claims |
| C2 | Effect of one kept firing: set it to its mean in the arm's sparse model (one firing per context), KL to the unedited pass; median, and share under a fixed floor; repeated with resampling in place of the mean | sparse model | + / + | Supporting (mechanism of the KL gain) |
| C3 | Coverage: unit ablated everywhere in the unmodified model, restored where the arm keeps it; predicate CE recovery, min(recovery, 1 − inverse); also at each unit's keep rate matched across arms | unmodified model | + / 0 | Eligible |
| C4 | Circuit size at fixed faithfulness inside each arm's sparse model (kept firings ranked by attribution to the task metric; smallest set that keeps 80% of the sparse model's own metric); IOI and MCQA | sparse model | + / 0 | Eligible |
| C5 | Describe once, weight per arm: detection and fuzzing of each (unit, activation-quantile bin) on the unmodified model with uniform sampling; an arm's score is the mean over the cells it keeps | unmodified model, judged | 0 / 0 | Eligible; carries the fallback |
| C6 | Explanation transfer: explanations written on the unmodified model, scored by detection on each arm's kept firings (a check of C5 inside the sparse models) | sparse model, judged | 0 / 0 | Check |
| C7 | Output coherence weighted by usage: Arad output score; share of the output vector's logit-lens mass on its top 25 tokens; with fixed layer weights | unmodified model | + / 0 | Eligible |
| C8 | Role transfer: cosine between the change in logits from switching a unit off in the sparse model and in the unmodified model; paired bootstrap over a fresh sample | both | + / 0 | Eligible |
| C9 | Rule simulability: a lookup on the current and previous token predicts a unit's sparse activation; patched into the sparse model; R = (KL ablated − KL simulated) / KL ablated | sparse model | 0 / 0 | Eligible |
| C10 | MIB keep-frequency ranking (IOI, MCQA) on Qwen3-0.6B and Qwen3-1.7B | unmodified model | + on IOI, − on MCQA | Descriptive (repeats an earlier test) |
| C11 | Causal predicates: the judge writes predicates from the tokens where switching the unit off costs most KL; predicate CE recovery; share of units at 0.75 or above | sparse model, judged | 0 / 0 | Eligible |
| C12 | Steering discrimination and intervention scoring | — | — | Not run: one three-way choice per unit needs about 9,000 units an arm to see 2 points |

A measure thought of after the first discovery result is marked exploratory and cannot be confirmed.

## Procedure

1. **Card.** Before a measure runs, its card goes in the ledger: formula, sample sizes, exclusions, the smallest
   difference that matters (above the top-k against M2 difference; at least 3 points for a judged score), predicted
   signs, the gate, what would refute it.
2. **Discovery.** Every measure on the list is screened; there is no early stop.
3. **Sceptic.** Each result, win or null, is recomputed from raw outputs by a reader with a fresh context who tries to
   refute it. The checklist: layer mix, keep-rate differences, token mix, concentration in a few units, survivorship,
   the correction absorbing effects, mean ablation favouring magnitude rules, judge shortcuts, leakage between
   explanation and scoring text, KL not matched.
4. **Freeze.** Code is frozen by commit. At most three measures go to confirmation: those that pass the gate, ranked by
   the size of the equal-KL difference against top-k in units of its interval.
5. **Confirmation, once.** Two contrasts per measure, both at equal KL (against top-k, against the tracked cut-off),
   two-sided, Holm-corrected, each measure at 0.05 / 3. A confirmed opposite sign is reported with equal prominence.
6. **Success.** Ahead of top-k and of the tracked cut-off at equal KL on both models, and not behind at equal count.
   Ahead of top-k only is reported as "thresholding with a variable count is ahead", not as a gain of the learned
   thresholds.
7. **Fallback, registered now.** On C5 at equal KL: the method is no more than 3 points below top-k (lower bound of the
   interval above −3), on both models. Read with the count: fewer units to read, none harder to read.

## Limits

- At most 12 measures screened and 3 confirmed. API spend at most $100, enforced by the client.
- GPU work on the Alliance cluster only. Nothing runs on the laptop but tests, tables and API calls.

## How it runs

Each round is one workflow: one agent per measure implements it as `src/lsae/experiments/interp/measures/<id>.py`
against the shared harness, checks it at full size, runs the discovery job and returns its numbers; one sceptic per
result; one agent that ranks what is left. Between rounds the results are written to the ledger and committed.
