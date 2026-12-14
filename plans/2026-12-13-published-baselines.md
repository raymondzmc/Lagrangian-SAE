# TASK: published baselines for the learned neuron mask (Qwen3-0.6B only, for now)

Written 13 Dec 2026 for the coding agent; last revised 13 Dec, 17:35 PT. Save this file as
`plans/2026-12-13-published-baselines.md`, keep a state file beside it
(`plans/2026-12-13-published-baselines-state.md`), and follow the repository's experiment skill (predictions before
runs, digest and postmortem per run, `runs/INDEX.md`).

This file is self-contained. Nothing in it changes the method, its configs, or the scoring code.

## 1. Goal and rules

Add four baselines from published interpretability work on the neuron basis, implemented faithfully, on
**Qwen3-0.6B only**. The lead author then decides which are kept for the other models. Do not start any run on
Qwen3-1.7B or a larger model under this plan.

| | Baseline | Source | Role in the paper |
|---|---|---|---|
| M1 | Top-K + KL distillation of the weights | Goodfire report | main table |
| M2 | Top-k + trained correction with the rank-1 term | Shabalin and Piotrowski | main table |
| M3 | Percentile-band mask, as published and with the trained correction | Goodfire report | main table |
| R1 | Cross-layer transcoders, as released | BluelightAI | reference row |

Already in the paper and not to be rerun: top-k alone; top-k + trained correction (re-mixing, and re-mixing +
bypass), tuned and as published; the released per-layer transcoders. The tracked cut-off and the own-scale
thresholds stay as ablations of the method.

Rules set by the lead author on 13 Dec:

1. **A baseline must be a published method** (a preprint or technical report counts). Where we pair a published
   selection rule with the trained correction, the pairing is ours and every table must say so.
2. **Do not spend time making the baselines better.** Implement each one as its source describes. Where the
   source gives no value, use the value named in this file. No learning-rate searches, no extra variants, no
   tuning.
3. **Dropped neurons are set to their mean in every arm that has the trained correction**, as in the method. Zero
   is used only where a baseline is run exactly as published and its source uses zero.
4. **Every trained arm gets the same training budget**: the same text, the same 40,000 contexts, one pass.
5. **Every included baseline gets the full benchmark scoring**, not only KL.
6. **Every hyperparameter must be a value that can be defended** (section 4).
7. **Methods built for faster inference are not run** (CATS, TEAL, SPON, WINA and relatives). They are cited as
   related work; see the end of section 3.

## 2. Setting shared by every arm (unchanged)

- Model: `Qwen/Qwen3-0.6B`, the same checkpoint as the reported runs (R1 is the one exception). Weights frozen
  unless an arm says otherwise.
- Every MLP layer is sparsified in the same forward pass.
- Budgets K = 32, 64, 128, 256 kept neurons per layer.
- Training: the text, context length, 40,000 contexts, batch size and order of the reported Qwen3-0.6B arms;
  loss = KL from the unmodified model's next-token distribution to the modified model's.
- Scoring: the existing routine. Test KL at exactly K, loss increase, top-1 agreement, and the task-behaviour set
  (ARC-Easy, HellaSwag, MMLU, IOI, MCQA). A threshold arm is scored with its thresholds scaled so that each layer's
  mean count on the 400 validation contexts is exactly K (`eval_matched`). A top-k arm keeps exactly K at every
  token.

Notation for one Qwen3 MLP (read sizes from the model config; do not hard-code):

```
g = SiLU(x @ W_gate)      # gate activation, size d_mlp
u = x @ W_up              # size d_mlp
a = g * u                 # the neuron value: input to W_down
y = a @ W_down            # MLP output
```

## 3. What to run

### M1. Top-K + KL distillation of the weights

- Source: Tigges, Kowal, McGrath, Lewis, Cammarata. "Neurons as an Interpretable Basis". Goodfire technical report,
  10 Nov 2026. https://www.goodfire.com/research/neurons-as-an-interpretable-basis , appendix "Extended Sparsity
  Results and Discussion", subsection "Fine-tuning for performance recovery". No code is released.
- Rule, as the report states it: the top-K mask is applied at every training step and **all weights are trained**;
  the masked student matches the unmasked model's next-token distribution under a KL loss. Dropped neurons are
  zero. No correction is added. The report's distillation stage used 91M tokens over 1,000 steps on the unmasked
  model's own reasoning traces plus 20% general text, and was followed by a reinforcement-learning stage.
- Our form: the distillation stage only. Mask = top K per token and layer by `|a|`. Teacher = a frozen copy of the
  original model. Our text, contexts and batch size, like every trained arm.
- Deviations to state: no reinforcement-learning stage; our text, not reasoning traces; 10M tokens, not 91M; a
  dense model, where the report's model is a mixture of experts and its score includes the routing weight.
- This arm changes the model's neurons and trains about ten times as many numbers as the other arms. Report it in
  its own row group, "weights trained".

### M2. Top-k + trained correction with the rank-1 term

- Source: Shabalin and Piotrowski. "Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are
  Neurons in Disguise". arXiv 2610.24521, Appendix A.1. PDF: https://arxiv.org/pdf/2610.24521 . No code is
  released.
- The paper has three trained forms. We ran two (re-mixing; re-mixing + bypass). The third, "recon+skip+rank1",
  was not run. The paper describes it as a per-neuron rank-1 contribution gated on the sign-split activation, with
  separate vectors for the positive and the negative side, and says these vectors are one-dimensional parameters
  trained with Adam.
- **Read Appendix A.1 in the PDF before implementing and copy its sentences on this term into the state file.**
  If it gives a formula, implement that formula. If it does not, choose between these two readings by which one
  the paper's wording supports, and record the choice and the reason:
  - Reading 1 (consistent with "one-dimensional parameters"): for each sign, a vector `p` of size `d_mlp` and a
    vector `q` of size `d_model`; the term added to the layer's output is `(m * p) @ 1 * q`, that is
    `sum_i m_i p_i` times `q`, where `m_i` is 1 when sign-split neuron i is kept at the token and 0 otherwise.
  - Reading 2: for each sign-split neuron a learned vector `v_i` of size `d_model`; the term is
    `sum_i a_i v_i` over kept neurons.
  If the wording supports neither clearly, implement reading 1 and label the row "our reading of the rank-1 form".
- Everything else is exactly the tuned top-k + trained correction arm (re-mixing + bypass + offset, dropped
  neurons at their mean, KL loss, the same optimiser, rate and budget). The rank-1 parameters start at zero, so
  the arm starts identical to that arm, and train at the same rate.
- Deviation to state: we train it in our frame (KL only, our optimiser), not with the paper's reconstruction term
  and Muon, because our tuned frame was at least as good as the published recipe for the two forms already run.

### M3. Percentile-band mask

- Source: the Goodfire report above, sparsity section (its Table 1 lists the bands P25–P75, P10–P90 and P5–P95
  beside the top-K masks).
- Rule, as the report states it: each neuron has its own percentiles, computed over its activations on a corpus,
  on the signed scale. A band is symmetric around the median (P10–P90 is the central 80%). An activation inside
  the neuron's band is mean-ablated; an activation outside it is kept unchanged. Raw activations are used.
- Our form: for a budget K the kept share is `f = K / d_mlp`, so the band of neuron i runs from its `f/2`
  percentile to its `1 - f/2` percentile. Compute the percentiles of `a_i` on 500 training contexts of our token
  file with the **unmodified** model. Inside the band the neuron is set to its mean over the same contexts (the
  report does not give the constant; record this). The band edges are then fixed.
- Two forms: **(P) as published**, nothing trained; **(C) + trained correction**, the same mask with our trained
  correction trained on the KL at the settings of top-k + trained correction (our pairing).
- Scoring at exactly K: for `eval_matched`, widen or narrow every band of a layer around each neuron's median by
  one common factor per layer. Report the KL and the mean count before this rescaling as well.
- Deviations to state: budgets (the report's widest band ablates 88.8% of activations; ours ablate 92% to 99%);
  a dense model; our calibration text.

### R1. Cross-layer transcoders, as released: reference row

- Source: BluelightAI, "Cross Layer Transcoders for the Qwen3 LLM Family"
  (https://www.lesswrong.com/posts/cW9AdDm2DZtbXBnvt/cross-layer-transcoders-for-the-qwen3-llm-family); weights
  at https://huggingface.co/collections/bluelightai/qwen3-cross-layer-transcoders . The post says they load in
  the `circuit-tracer` library. It gives no widths, sparsity, training text or scores: read the model cards and
  record what they state.
- These are for **Qwen3-0.6B Base**, a different checkpoint from our arms. Evaluate on that checkpoint, against
  that checkpoint's own outputs, on our test text: every MLP replaced by the transcoder's reconstruction, no error
  term. Report test KL, loss increase, top-1 agreement, the benchmarks, and the mean number of active features per
  layer and in total. Nothing is trained and nothing is matched to K.
- Check first: with the error term switched on, the replacement must reproduce the checkpoint's outputs (KL 0 up
  to numerical precision). Use the tokenisation the library expects, as in the per-layer transcoder evaluation,
  and report both conventions if they differ.
- Label the row "reference: different checkpoint, count not matched". Do not compute a difference to the method
  from it.

### Not run: cite only

- **CATS** (Lee et al., COLM 2024, https://arxiv.org/pdf/2404.08763), **TEAL** (Liu et al., ICLR 2025,
  https://arxiv.org/pdf/2408.14690), **SPON** (Xu et al., ICML 2026, https://arxiv.org/pdf/2512.12744), Prox,
  SATS, TopK-Guided, Deja Vu, R-Sparse, ActTail. All are built for faster inference at 30% to 70% sparsity. In
  related work, say that they threshold or select activations per token for speed, that TEAL's rule on the MLP
  intermediate is a fixed magnitude cut-off per layer, which is the kind of rule our cut-off arms use, and that
  the paper makes no speed claim.
- **WINA** (Chen et al., ICLR 2026, https://arxiv.org/pdf/2505.19427). In its official code
  (https://github.com/microsoft/wina, commit `f31fcc3`, `wina/mlp.py`, lines 33 to 36) the weighted score is used
  for the gate projection's input only; the MLP neurons are selected by plain magnitude. Cite it beside top-k
  alone.
- Matryoshka attribution, attribution-ranked circuits, end-to-end SAEs: different problems (per task, or one
  layer with dictionary training).

## 4. Hyperparameters: every value and why it can be defended

The order of sources: the baseline's own source; where it gives none, the value this paper already uses and
validated for the same component; where neither exists, the standard value for that kind of training, stated as
our choice. Nothing is searched. Put this table, with the values actually used, in the paper's appendix.

| Arm | Setting | Value | Why it can be defended |
|---|---|---|---|
| M1 | Optimiser, rate, schedule, clipping | AdamW, 1e-5, 200 warm-up updates then constant, clip 1.0, weight decay 0 | Not stated in the report (it gives 1e-6 for the later reinforcement-learning stage of a 35B model). 1e-5 is the low end of the standard range for fine-tuning all weights of a pretrained language model; the schedule is the one in Shabalin and Piotrowski's published recipe |
| M1 | Tokens, batch, contexts | those of every trained arm | Equal training budget across arms |
| M2 | Everything but the rank-1 term | exactly the tuned top-k + trained correction arm (rate 1e-4) | The arm it extends; the rate was chosen on validation for that arm |
| M2 | Rank-1 parameters: rate, initialisation | 1e-4, zero | The same rate as the rest of the correction; zero makes the arm start exactly at the arm it extends |
| M3 | Calibration set for percentiles and means | 500 training contexts | About 128,000 tokens, so the narrowest tail (0.5% at K = 32) rests on about 640 values a neuron |
| M3 (C) | Trained correction: optimiser, rate, batch, tokens | exactly those of top-k + trained correction (rate 1e-4) | The same component at the same settings in every arm, the method included; the rate was also checked for the fixed cut-off (3e-5 and 3e-4 were both worse at 64 a layer) |

- One fallback for M1, for failure only: if the training KL stays above its starting value for 200 consecutive
  updates after warm-up, the run has diverged. Rerun it once at 3e-6 and report both runs.
- **Health numbers on every trained baseline (reported, not acted on).** For each trained run report the
  validation KL at the start and at the end, and the change in training KL over the last tenth of training. Report
  the same two numbers for the method and for top-k + trained correction at the same setting, from their existing
  logs (no arm in this paper had fully converged at this budget, so "still improving" alone is not a fault). Mark
  a baseline run "failed" only if its final validation KL is above its starting one. Do not rerun or re-tune a run
  because of these numbers.

## 5. Correctness checks (stage A, before any training)

Unit tests in `tests/test_published_baselines.py`:

- M1 before any training step gives the same outputs as top-k alone.
- M2 before any training step gives the same outputs as top-k + trained correction at its start.
- M3: on the calibration contexts and the unmodified model, every neuron is kept on a share of tokens within 5%
  (relative) of `f`, and each layer's mean count is within 1% of K; a value on a band edge is treated the same way
  everywhere.
- Every arm at `K = d_mlp` gives KL 0 against the unmodified model.
- R1 with the error term on gives KL 0 against its own checkpoint.

## 6. Order of work, cost and cap

Single-run noise on this model is 1.4%. An arm is **close** if its seed-42 test KL is within 25% of the method's
at K = 64 or at K = 128.

| Stage | What | Runs | Cost |
|---|---|---|---|
| A | Section 5; the reading of M2's term; M3 (P) at the four budgets; R1 | no training | about $4 |
| B | M2: seeds 42, 0, 1 at the four budgets | 12 | about $7 |
| C | M1: seeds 42, 0, 1 at K = 64 and 128; seed 42 at K = 32 and 256 | 8 | about $8 |
| D | M3 (C): seed 42 at the four budgets | 4 | about $2.50 |
| E | Only if close: seeds 0 and 1 at K = 32 and 256 for M1 (4 runs); seeds 0 and 1 at the four budgets for M3 (C) (8 runs) | 0 to 12 | up to about $8.50 |

- M2 extends the main baseline and will be close to it, so it has three seeds everywhere from the start.
- Expected total: **about $21.50 to $30, about $27 to $38 with downloads, uploads and failed machines.**

**Hard cap: $40.** Do not ask for approval inside the cap. Stop and report if the account holds less than the next
stage needs, or if a stage would pass the cap. Finish stages in order so that a stop leaves complete tables.

**After stage E, stop.** Report the tables and, for each of M1, M2, M3 and R1, one line on whether it is worth
carrying to Qwen3-1.7B and the larger models: how close it came to the method, what it cost, any trouble running
it. The lead author chooses.

## 7. Before the runs: predictions

Write your own predictions in the state file before stage A. The lead's, for the record:

1. M2 is within 3% of top-k + trained correction at every budget (the re-mixing matrix already does most of what
   a per-neuron term can do), so the method's lead over it is about what it is over top-k + trained correction.
2. M3 (P) is near the earlier mask alone (0.99 at K = 64), far below top-k alone (2.63).
3. M3 (C) is between the own-scale thresholds arm (0.3776 at 64) and the fixed cut-off (0.4037), and above the
   method (0.3632). It is close.
4. R1 is several nats, as the per-layer transcoders were.
5. M1 is not predicted. Training every weight may put it below every frozen arm.

## 8. Reporting

- **Main table** (consolidated results, section "Published baselines"): per budget, test KL and the benchmark
  scores for top-k alone, top-k + trained correction, M2, M3 (P), M3 (C), M1 and the method. Mean of three seeds
  where run, seed 42 otherwise, marked. For three-seed arms give the method's difference as the mean of per-seed
  differences and the verdict by the existing rule (lower in every seed and at least 15% lower on the mean =
  "beats"; otherwise the signed difference with no claim). Quote the noise lines (1.4% for one run, 2.9% for three
  seeds).
- **Reference rows**, below the table: the per-layer transcoders as already reported, and R1.
- Label every row: "as published", "+ trained correction (our pairing)", "our reading of the rank-1 form" where it
  applies, or "weights trained".
- For M3, report the mean count before `eval_matched` as well as after.
- One table of every deviation from each source (text, budgets, checkpoint, zero or mean, loss, rates, optimiser).
- If a baseline is lower than the method anywhere, report it first, in the summary.
- Configs in `configs/published-baselines/`; one line per run in `runs/INDEX.md`.

## 9. Do not

- Re-tune or change the method, its configs, or the scoring.
- Tune, extend or vary any baseline beyond what this file states.
- Run any method listed under "Not run".
- Make or imply a speed or efficiency claim for the method.
- Put any login token on a rented machine (Qwen3 needs none; if a BluelightAI repository is gated, stop and report).
- Describe a pairing with the trained correction as the published method.
