# The neuron-basis plan in one document: what was run, what it shows, what is left, and ICML 2027

Plan: `plans/archive/2026-11-17-icml-neuron-basis.md`. Written 2026-11-19 for the lead author, as the single document to read. It covers every run
from 17 Nov to 19 Nov, including runs that failed, were lost, were superseded or were never run; what the evidence
supports; what is in hand for the submission; what is still open and what each open item waits on; and an assessment
of the ICML 2027 route (abstract 14 Jan, paper 22 Jan).

## 1. In one paragraph

582 runs finished and are on the laptop (168 of them trained a mask, the rest scored a fixed or untrained one),
plus 18 price reads and one downstream pilot, on three models: GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B. Gate 1
passed, gate 2 did not stop the direction, gate 3 was unresolved, and gate 4 stopped at a pilot that said yes. The
result that survives every check is narrow and strong: at 2% to 10% of MLP neurons active, learned per-neuron
thresholds leave 36% to 81% less KL than the best of eight training-free masks, on all three models, in every seed.
Two findings limit it: on the gated Qwen models the learned mask loses from 30% of neurons active, and a trained
linear correction on plain top-k beats every mask. Spend: $62.78 of the plan's $145 caps plus the $12 you approved
for the final matrix; credit $120.04; no machine is running.

## 2. What was run, block by block

| Block | Purpose | Runs finished | Report |
|---|---|---|---|
| Gate 0 | timing on Qwen2.5-1.5B | 1 of 2 (8 contexts ran out of memory, as the pilot was meant to test) | `2026-11-17-gate-0.md` |
| Gate 1, wave A | learned mask at 30% and 50%; T3's runs rescored; every untrained arm and reference at five budgets; re-allocation at T3's budgets | 326 | `2026-11-18-gates-1-2.md` |
| Gates 1 and 2, wave B | per-layer threshold (CATS), greedy pilots, correction pilots, static-gate pilots | 60 | the same |
| Gates 1 and 2, wave C | the choices of wave A: greedy at its move, the correction at its rate, the static gate, re-allocation at 30% and 50%, the interpolated coefficient | 71 | the same |
| Gates 1 and 2, wave D | the convergence rule's four doubled cells (GPT-2 5% and 50%, Qwen 30% and 50%), every trained arm at twice the steps | 30 | the same |
| Gates 1 and 2, after D | corrections from the doubled learned runs; re-allocation from them | 18 | the same |
| Gate 2, ablations on GPT-2 | per-layer threshold, per-layer multiplier, static gate, zero off value, fixed-coefficient sweep | included above | the same |
| Gate 2, price read | GPT-2, top-k and the learned mask at 5% | 6 reads | the same |
| Gate 3 | Qwen2.5-1.5B at 5% and 30% against the best untrained arms on Qwen2.5-0.5B | 26, then 8 doubled, then 6 re-allocations | `2026-11-18-gate-3.md` |
| Gate 4 pilot | GPT-2 small on MIB's IOI: task-trained thresholds, the task-agnostic mask, references, re-initialised control | 1 job (15 task-trained masks, 3 on the random model) | `2026-11-18-gate-4-pilot.md` |
| Final review reruns | attribution reference with the corrected gradient | 30 | `2026-11-18-gates-1-2.md` |
| Final matrix, rented part | gate 2's grid on Qwen2.5-0.5B; price reads on both Qwen models | 36 runs, 12 reads | `2026-11-19-final-matrix-qwen.md` |

Totals on the laptop for this plan: GPT-2 small 247 runs and 30 doubled; Qwen2.5-0.5B 246 and 18 doubled; Qwen2.5-1.5B
27 and 14 doubled; 18 price reads; the pilot. Every run has a config file, a checkpoint and a `final.json` naming the
commit it ran from.

## 3. What failed, was lost, superseded or not run

### Failed and recovered (no result lost)

| What | Effect | Recovery |
|---|---|---|
| 10 rented machines failed set-up (8 bandwidth or GPU checks, 1 offline at start, 1 failed the GPU smoke test) | their queues never started | every queue rerun on a new machine |
| 1 GPU died mid-queue (CUDA unknown error) | 2 runs failed | rerun |
| Greedy allocation ran out of memory on Qwen and GPT-2 (it cached every calibration batch's output) | 13 greedy pilots failed | code fixed (one batch at a time), all 13 rerun |
| Collectors died when a session ended (twice) | no fetch for about 20 minutes | restarted; the collector now runs in a session of its own |
| A fetch brought a result without its checkpoint | the machine was held, as designed | fetched again by hand |
| Two ledger writes lost to concurrent writers | ledger showed destroyed machines as live | corrected; writes are now locked |

### Superseded (kept under `runs/`, not read by any rule)

- The 30 attribution scorings first reported, whose gradient stopped at each later MLP (`runs/_superseded/attribution-detached/`).
- In the six doubled cells (GPT-2 at 5% and 50%, Qwen2.5-0.5B at 30% and 50%, Qwen2.5-1.5B at 5% and 30%), the
  short-step runs of every trained arm; the rule reads the doubled ones.
- The 8 skip-only correction pilots, which ran before the source check by mistake; kept as a labelled ablation.

### Results that stand but carry a caveat

- **The correction on the learned mask** drifted 12% to 33% off its budget in training (thresholds frozen, no
  multiplier on the count), so whether learned thresholds help under a correction is unknown.
- **The static hard-concrete gate** never reached its budget in training (about 1.5 to 17 times K open at the end);
  it is scored at exactly K. The leads over it (88% to 96%) overstate the gap to a properly trained static gate.
- **Gate 4's re-initialised control** kept no log or count, and its full-budget check passes by construction; the
  pilot's attribution reference used the wrong gradient and the prompt's loss, not the answer's.
- **The price read's two estimators measure different things** (the exact toggle lets later gates re-decide), so
  their disagreement may not mean the marginal read is wrong.
- **Doubling the steps made the 1.5B mask worse at 30%** (KL 0.228 against 0.206, on validation too). Not understood.
- **The convergence rule was applied in part on GPT-2:** only the 5% cell was doubled after its one-seed check,
  where the plan's wording would have doubled 2% and 10% too. Leads there are 70% and 80%.

### Not run

| Item | Why |
|---|---|
| Gate 4's full comparison against MIB's methods | stopped by the lead author on 18 Nov |
| Gemma-2-2B (main result, price read, transcoder comparison against Gemma Scope) | needs the co-author cluster (its weights need your Hugging Face login, which stays off rented machines); no date yet |
| Frozen-commit reruns of every headline number | the plan dates them to 18 Dec |
| The interpolated fixed coefficient on Qwen2.5-0.5B | would have passed the $12 cap of the final matrix |
| The correction on Qwen2.5-1.5B on more than one seed | the plan's gate 3 asked for one seed |
| Three superseded configs (one re-allocation, one static gate, one re-allocation in doubled cells) | their doubled versions replace them |
| Wave 2 of the dead-latent check (the plan of 16 Nov) | lost with its machines on 17 Nov; rerun called off |

## 4. What the evidence supports

| Claim | Status | Evidence |
|---|---|---|
| Learned per-neuron thresholds beat every training-free mask at 2% to 10% of neurons active | **Strong**: three models, three seeds, leads of 36% to 81%, against baselines checked against their sources | gates 1 and 3 |
| ... at every share up to 50% | **Only on GPT-2 small.** On both Qwen models it loses from 30% | gates 1 and 3 |
| The gain needs per-neuron and input-dependent thresholds; it does not come from the shared budget or the off value | **Strong on two models** | gate 2, final matrix |
| One price across neurons explains the gain (contribution 2) | **Not shown**; cut. The price spread narrows most where the gain is largest, as a description | price reads on three models |
| Where a projection exists, dual ascent reproduces BatchTopK; a multiplier lands on budget in one run | **Strong**, from the earlier rounds and T4, plus the fixed-coefficient sweeps here (6.5% to 75% off) | controls |
| The mask is a faithful circuit downstream | **A pilot**: one task, one model, on its own size axis; a clean curve and a passing control | gate 4 pilot |
| The learned mask is the best sparse neuron basis | **No**: top-k with a trained correction halves its KL at 5% | gates 1 to 3 |

## 5. What is in hand for the submission

| Piece | Where | State |
|---|---|---|
| Full paper draft, on the narrower claim | `paper/draft.md` | written; section 4 covers two models; Gemma-2-2B marked **[cluster]** |
| Figures 1, 3, 5 | `paper/figures/`, made by `scripts/figures.py` from `runs/` | done |
| Appendix of full tables | `paper/appendix.md`, made by `scripts/make_appendix.sh` from `runs/` | done; the batch-size sweep, dead latents and the negatives still to be added from the reports |
| Impact and compute statements | `paper/statements.md` | drafted; cluster hours to be added |
| Anonymised code archive | `bash scripts/make_anonymous_archive.sh <out.zip> <identifying words>` | works; its own suite passes on the archive (643 tests) |
| Gate reports and the decision memo | `reports/archive/2026-11-17-gate-0.md`, `2026-11-18-gates-1-2.md`, `2026-11-18-gate-3.md`, `2026-11-18-gate-4-pilot.md`, `2026-11-19-final-matrix-qwen.md`, `2026-11-18-decision.md` | done; corrected after the final code review |

## 6. What is still open, and what each item waits on

| Item | Plan date | Waits on |
|---|---|---|
| Gemma-2-2B: the learned mask and the best baselines at 5% and 30%, the price read, the comparison with the Gemma Scope transcoders | 11 to 18 Dec, final runs from 21 Dec | the co-author cluster (Gemma's weights need the lead author's Hugging Face login, which never goes on a rented machine); no date yet |
| Code freeze and the frozen-commit reruns of every headline number | 18 and 21 Dec | the date; on rented machines they would need a new approval |
| The correction under the learned mask, trained properly (thresholds and correction together at K) | not in the plan; proposed in section 7 | a yes (about $5 to $10 on rented machines) |
| Gate 4's full comparison against MIB's methods | 28 Nov to 11 Dec | stopped by the lead author on 18 Nov |
| All tables generated from the final runs; no new experiments after | 4 Jan | the final runs |
| Full draft to the co-authors | 8 Jan | the final runs and the lead author |
| OpenReview profiles of all six authors checked | 12 Jan | the authors |
| Abstract registered; author list final; reciprocal reviewer named | 14 Jan | the lead author |
| Internal freeze; two co-authors read as hostile reviewers | 19 Jan | the co-authors |
| Paper submitted | 22 Jan | the lead author |

Nothing is running and nothing is billing. Credit: $120.04 (19 Nov). The plan's reserve has about $27 left after the
final matrix's rented part.

## 7. Is ICML 2027 feasible?

**Logistically, yes.** A full draft exists (`paper/draft.md`), its figures are generated from the runs, and every
number in it traces to a report. What is left before 22 Jan is small in compute and large in people:

| Before the deadline | Needs | Time |
|---|---|---|
| Gemma-2-2B: the learned mask and the best baselines at 5% and 30%, three seeds; Gemma Scope comparison | the cluster | about 2 to 4 GPU-days |
| Frozen-commit reruns of the headline numbers | the cluster or about $15 to $25 of rental | 1 to 2 days |
| Co-author draft, two hostile reads, OpenReview profiles, the reciprocal reviewer, abstract and submission | you and your co-authors | the plan's dates from 8 to 22 Jan |

Without the cluster by mid-December the paper has three models with 1.5B as the largest, which the plan already
allows for.

**On acceptance, my judgment is about 10% to 15%, and not a calculation.** The plan put the "gates 1 to 3 pass, modest
downstream" row at 15% to 20%; this is below it because gate 3 is unresolved and because of the correction result.

What counts for it:
- The core effect is large, consistent across three models and every seed, and survives a strong, source-checked
  baseline set with matched-count scoring and pre-registered rules.
- The ablations locate the gain clearly, and the controls make the paper honest about where the formulation adds
  nothing.
- A downstream instrument with a passing re-initialised control.

What counts against it:
- **Reviewers in this line work at 4B to 35B parameters and often at 8% to 30% of neurons.** The result is up to
  1.5B, and on the gated models it loses from 30%.
- **A trained correction is the stronger method.** A reviewer will ask why not use it; "it changes the model" is a
  real answer for interpretability, but it must be argued, and the combination is untested.
- **The theory claim is gone.** Without contribution 2 the paper is empirical, which is fine, but the "one price"
  framing in the title and introduction no longer has support.
- **The downstream section is a pilot on one task,** not comparable to MIB's leaderboard.

**What would move the odds most within the time, in order:**
1. **Gemma-2-2B at low shares,** and if the cluster allows, one 4B to 8B model. A lead there answers the scale
   question at the shares the claim is about.
2. **The correction under the learned mask, run properly** (thresholds trained jointly with the correction under the
   multiplier, so the count stays at K). If learned thresholds plus a correction beat a correction on top-k, the
   correction stops being a threat and becomes part of the method. On rented machines this is about $5 to $10 and
   can run now.
3. **Retitle and reframe** around "keeping a few percent of a frozen model's neurons without changing its weights",
   dropping the one-price argument from the title and introduction.
4. Gate 4's full comparison only if a shared size axis can be argued; otherwise keep the pilot as a short section.

**My recommendation:** submit to ICML only if item 1 lands by about 10 Jan. Run item 2 now, since it is cheap, can be
done on rented machines and could change the paper's central comparison. Otherwise NeurIPS 2027, with a 4B to 8B model
and the high-share question answered, is the stronger paper. The ARR January deadline (4 Jan) remains open for the
controls paper, but would rule out ICML for the same manuscript.

## 8. Update of 20 Nov: the joint correction test and the drift check

Two tests ran on 19 and 20 Nov, under rules committed before the runs ($5.06; `reports/archive/2026-11-20-drift-and-joint.md`).

- **Item 2 above, the joint correction test: no.** Thresholds and the correction trained together beat top-k with
  the correction by 26% on GPT-2 at 5%, but are level with it on Qwen2.5-0.5B at 5% (+1.2%). By the rule the
  correction stays a stronger competitor; it does not become part of the method. On Qwen a trained correction on
  plain top-k matches everything the learned thresholds add.
- **The loss from 30% on Qwen looks like a tuning failure.** The training logs show the learned mask's KL on Qwen at
  30% and 50% rising after warm-up in every run; on GPT-2 and at low shares it does not. With the threshold rate at
  0.01 in place of 0.1 (T3's, set on GPT-2), Qwen2.5-0.5B at 30% goes from 29% behind one threshold per layer to 25%
  ahead, on one seed: "gap closed" by the drift rule, short of a lead. Not yet run: three seeds, 50%, Qwen2.5-1.5B,
  and whether the lower rate costs anything at 5%.

What this does to section 7: the second point against ("a trained correction is the stronger method") stands and is
now tested, not open. The first ("on the gated models it loses from 30%") may go, if the follow-up holds. **My
judgment stays at about 10% to 15% until it does; if the follow-up confirms the lower rate at three seeds on both
Qwen models without a cost at 5%, I would put it at about 15% to 20%.** The follow-up is about 8 GPU-hours, $4 to $5,
on rented machines, waiting for your yes. The recommendation (ICML only if Gemma-2-2B lands by about 10 Jan) does not
change.
