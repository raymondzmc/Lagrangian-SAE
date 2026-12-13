# A sparsity budget for the neuron basis: detailed plan to the 18 Dec decision

> **For agentic workers:** REQUIRED SUB-SKILL: use `sparsity-budget-experiments` for every gate and
> `vast-machines` for every rented machine. Build tasks follow `superpowers:test-driven-development`.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** decide by Fri 18 Dec 2026, through five gates with rules fixed here, whether learned per-neuron
thresholds under one KL-priced budget lead an ICML 2027 paper (abstract 14 Jan, paper 22 Jan, AoE).

**Approach:** the neuron mask of T3 (`src/lsae/trainables/mask.py`) is kept as trained. The work is
(a) stronger baselines and ablations beside it, (b) the same comparison at 30% and 50% active and on
Qwen2.5-1.5B, (c) a price read on neurons, (d) a downstream pilot on MIB. Every run has a config file,
every table comes from `scripts/tables.py`, and every rule below is read by a tested function.

**Tech stack:** Python 3.12, PyTorch 2.7.1, TransformerLens 2.16.1, the repository's fused forward pass
(GPT-2) and hooks (Qwen), `scripts/fleet.py` on rented RTX 4090s.

**Source:** the lead author's submission plan of 17 Nov 2026 ("ICML 2027 submission plan: a sparsity budget
for the neuron basis"). It is in git history at the commit before this file's and is otherwise replaced by
this plan. Pass rules are not edited after results; a change to this file is its own commit, made before
the results it governs are looked at, and named in the report.

---

## 1. What the repository already answers (gate 0, read on 17 Nov)

The source plan was written without sight of T3's configs or of anything after 12 Nov. Reading the
repository settles most of gate 0 and changes seven things in the plan.

| Gate 0 item | Answer | Where |
|---|---|---|
| T3's fixed-coefficient sweep | Done. A fixed coefficient matches the multiplier at equal sparsity: within 0.1 points on GPT-2 small (three seeds), 0.1 to 1.9 points ahead on Qwen2.5-0.5B (one seed). Held at the multiplier's final value from step 0 it ends 21% to 36% under budget | `reports/archive/2026-11-12-t3.md` |
| Re-allocated top-k | Done. It gains 2% to 5% over uniform top-k on GPT-2 and 2% on Qwen. **The stop rule (within 15% of the learned mask) is not met** | same |
| Qwen2.5-0.5B repeat | Done. KL 61%, 54%, 41% below uniform top-k at 2%, 5%, 10% active, worst seed. **The stop rule (no gain) is not met.** The gain shrinks as more neurons are kept | same |
| Surviving checkpoints | Every trained run of both models (`M-dual` 9 + 9, `M-fixed` 27 + 9) and every Qwen run. Untrained GPT-2 arms have none and need none. Logs are every 20 steps, not every step | `runs/t3-*`, `runs/t3q-*` |
| T3's gate | Kept when `abs(a_i - b_i) / s_i > theta_i`. `b_i` is the neuron's mean activation, `s_i` its mean distance from that mean, both from calibration batches. A dropped neuron takes `b_i`, not zero. One threshold for both signs | `src/lsae/trainables/mask.py` |
| T3's training | Adam, learning rate 0.1, cosine to 0.1x, 100 warm-up steps; kernel width 0.2; one uncapped proportional-integral multiplier, step 0.1, gain 1. GPT-2: 2,500 steps of 8 contexts of 1,024 tokens. Qwen: 5,000 steps of 8 contexts of 256 tokens | `configs/t3`, `configs/t3q` |
| Cost per run | GPT-2: 889 s. Qwen2.5-0.5B: 1,517 s. Both on one RTX 4090 | `final.json` of those runs |
| Position 0 | Excluded from the KL and from the count; masked like every other position | `mask.py`, `evaluation/mask.py` |
| Dead-latent check | No final report. Wave 1 is read; wave 2 was lost with its machines and its rerun was called off on 17 Nov. Interim reading: at k = 16 the warm start's lead was an untuned baseline; at k = 256 it is unresolved | `reports/archive/2026-11-17-dead-latents-interim.md` |
| Timing pilot on Qwen2.5-1.5B | **Not done.** It needs a rented GPU and so a yes | Task 14 |

### Changes this makes to the source plan

1. **Contexts and steps are T3's**, not 128-token contexts at 64 or 32 a step. The source says T3 wins where
   it fixes a value.
2. **The off value is the mean.** The source's ablation "mean replacement in place of zero" is inverted:
   the ablation is zero in place of the mean.
3. **Thresholds already start at budget**, at per-neuron percentiles. That start is the `M-pct` arm, which
   is worse than uniform top-k at every budget.
4. **T3 ships the last value of each threshold.** New runs also keep the geometric mean over the last 5% of
   steps and report both; the rule reads the last value, with the common scale re-solved for every arm.
5. **Per-neuron percentile thresholds are already a tested baseline** (`M-pct`). The CATS-style arm added
   here is one threshold per layer.
6. **Money.** Credit is $182.82, not about $190. The gate caps total $145, so the reserve is $37.82.
7. **The warm-start section stays closed.** Without wave 2 the paper cannot claim better SAE
   reconstruction than BatchTopK, which is what the source's "does not claim" list already says.

Standing on the existing arms, before any new run (mean over seeds, as T3 scored them): the learned mask's
KL is 72%, 82% and 85% below the best untrained arm on GPT-2 and 60%, 53% and 39% below on Qwen2.5-0.5B. Gate 1 therefore turns on the new
baselines and on 30% and 50% active, where the Qwen trend points down.


### Changes after the source check (17 Nov, before the first run of each arm named)

Task 12 read the sources (`reports/data/2026-11-baseline-sources.md`). Decided without the lead author:

- **`L-pct` (CATS)** matches. Its calibration is T3's 4 batches (32,768 tokens on both models), not 1M, and each
  layer's threshold is set with the earlier layers already masked. No code change.
- **`topk-greedy`** is "greedy cross-layer allocation, ours, after TEAL". TEAL allocates within a block across its
  matrices; with only the MLP's output projection sparsified it reduces to `L-pct`, which is the faithful TEAL
  analogue in the paper.
- **The correction** of Shabalin and Piotrowski is `y R + x S + b`, with R from the identity on the masked output, S
  and b from zero (their appendix A.1, "recon+skip"). The arms that carry the rules are `topk-uniform+rcorr` and
  `M-dual+rcorr`. The skip term alone (`+corr`, built first) is kept as a labelled ablation, seed 42 pilots only;
  its 8 pilots were launched with wave A by mistake before this check. Their loss is FVU plus KL and they train
  for about 164M tokens; ours trains on KL alone for the learned arm's steps (20.5M tokens on GPT-2, 10.2M on Qwen),
  so the paper states the gap.
- **`HC-static`** takes the published recipe: every gate starts open (log alpha 10), the count's target moves
  linearly from all neurons to K over the first 80% of steps, and the rate grid is {0.1, 0.8} (Edge Pruning uses
  0.8). Started at the target count, most gate samples were clamped at zero with no gradient.
- **Gate 4.** MIB's neuron is an output dimension of a node, not an MLP hidden unit, so a per-token neuron mask is
  not a valid MIB circuit. The pilot scores masks with MIB's faithfulness metric and splits on our own size axis
  (the share of MLP neurons kept), labelled as not comparable to MIB's leaderboard. MIB releases GPT-2 small on
  IOI only and Qwen2.5-0.5B on IOI and MCQA (not arithmetic), and does not run Edge Pruning; its mask-based method
  with released numbers is UGS. The full comparison, if the pilot says yes, is on those three task-model pairs
  against EAP-IG and UGS from MIB's released results.

---

## 2. Rules fixed before any run

From the source, with each open phrase given one reading. The lead author can veto any reading before
the first run of the gate it governs.

- **Budget unit.** K is the mean number of MLP neurons kept per token, summed over layers. The share is
  K over all MLP neurons. Each K is a multiple of the number of layers.
- **Matched scoring.** Every arm is scored at K on held-out tokens. Top-k arms keep exactly K. A threshold
  arm's common scale (one number multiplying all its thresholds) is solved by bisection on validation rows
  until its count is within 0.1% of K, then the test rows are scored once. A cell whose test count is more
  than 1% from K is reported as off target and is not read.
- **Lead.** `lead = 1 - KL(learned) / KL(competitor)`, paired by seed. A lead holds when it is at least 30%
  in every seed. It fails when its mean over seeds is under 15%. Anything else is unresolved.
- **Best competing arm.** At each model and budget, the untrained arm with the lowest mean KL over seeds.
  `topk-realloc` counts as untrained here although its allocation comes from a trained run; that is the
  conservative reading. The attribution reference, random and inverse selection, and every arm that
  changes the model's weights are reported and are not competitors.
- **Within 15% (ablations).** An ablation is within 15% of the full method when the full method's mean
  lead over it is under 15% at both of gate 2's budgets.
- **Baseline fairness.** A baseline's free settings get the grid in section 4 and are chosen on validation
  rows at seed 42. The learned arm keeps T3's settings and gets no new pilot.
- **One round per gate.** No second grid, arm or budget after a result has been seen.
- **Kept from every run.** The final checkpoint and a log line per step. Mask checkpoints are under 2 MB,
  so they are fetched with the results before any machine is destroyed.
- **Convergence.** New trained runs score the validation rows at 90% and 100% of their steps. If the two
  KLs differ by more than 1% (mean over seeds) the cell's steps are doubled once, for every trained arm of
  that cell, and the report says so.
- **Reporting.** Every arm that ran is reported, failures included. Tables are generated, never typed.
- **Deviations** are listed in the report as decided with or without the lead author.
- **Spend.** Each gate's cap is a stop. No GPU run beyond a smoke test starts until its estimate has been
  given and the lead author has said yes. A gate that reaches its cap reports what it has.
- **Machines.** Experiments run on rented GPUs, never on the laptop. The script that reads, fetches and
  destroys machines runs detached from the session (Task 13). On 17 Nov a session-bound watcher cost ten
  runs and $16.94.

---

## 3. Settings

### Models and data

| | GPT-2 small | Qwen2.5-0.5B | Qwen2.5-1.5B | Gemma-2-2B |
|---|---|---|---|---|
| Run-name prefix | `ng` (new), `t3` (existing) | `nq`, `t3q` | `nq15` | cluster |
| MLP neurons | 12 x 3,072 = 36,864 | 24 x 4,864 = 116,736 | 28 x 8,960 = 250,880, checked at set-up | checked at set-up |
| Token file | `openwebtext-gpt2-s42.npy` | `openwebtext-qwen2.5-c256-s42.npy` | the same Qwen file, after checking the two tokenizers agree | to build |
| Train, val, test rows | 0 to 300,000; to 301,000; to 303,000 | 0 to 40,000; to 41,000; to 43,000 | as 0.5B | n/a |
| A step | 8 contexts of 1,024 tokens | 8 contexts of 256 | 8 of 256; 4 if memory fails | n/a |
| Steps | 2,500 | 5,000 | 5,000 | n/a |
| Calibration batches | 4 | 16 | 16 | n/a |
| Scale solved on | 100 validation contexts | 400 | 400 | n/a |
| Test tokens | 1,000 contexts, 1.02M | 2,000 contexts, 0.51M | 2,000 contexts, 0.51M | 0.5M |
| Never-active read | 9,800 held-out contexts, 10.0M tokens (`...-heldout9800.npy`) | the test rows, 0.51M | the test rows | n/a |
| Forward pass | fused | hooks | hooks | n/a |

- Qwen2.5-0.5B's test split holds 0.51M tokens. The source asks for 1M; a second token file for the
  difference is not worth a build. The never-active read on Qwen uses the same 0.51M.
- Seeds are 42, 0, 1. A seed changes the order of training data and the calibration batches.
- New trained runs log every step (`log.every_steps: 1`).

### Budgets

| Share | GPT-2 small K (per layer) | Qwen2.5-0.5B K | Qwen2.5-1.5B K |
|---|---|---|---|
| 2% | 732 (61) | 2,328 (97) | |
| 5% | 1,848 (154) | 5,832 (243) | 12,544 (448) |
| 10% | 3,684 (307) | 11,664 (486) | |
| 30% | 11,064 (922) | 35,016 (1,459) | 75,264 (2,688) |
| 50% | 18,432 (1,536) | 58,368 (2,432) | |

### Metrics recorded for every scored cell

KL to the unmodified model; loss increase; top-1 agreement; the realised count overall, per layer, and its
standard deviation over tokens; the share of neurons never kept on the scored tokens; GPU-seconds.

---

## 4. Arms

Each arm is defined as this pipeline builds it. Where an arm follows a published method, Task 12 checks the
definition against the source before the arm's first run and records every difference.

| Arm | Definition | Trains | Grid | Status |
|---|---|---|---|---|
| `M-dual` | T3's learned thresholds under one multiplier | thresholds | none | 18 runs exist at 2%, 5%, 10% |
| `topk-uniform`, `topk-pooled`, `topk-contrib`, `topk-pooled-contrib`, `topk-realloc`, `M-pct` | T3's definitions | no | none | exist at 2%, 5%, 10%; rescored |
| `L-pct` (CATS style) | One threshold per layer on `abs(a - b)`, set where the layer keeps K / layers per token on 1M clean calibration tokens; common scale re-solved on the masked model | no | none | new |
| `topk-greedy` (TEAL style) | Per-layer top-k. Start uniform. Each iteration estimates, on 4 calibration batches in rotation, the KL change from giving each layer `m` fewer and `m` more neurons; moves `m` from the cheapest donor to the best receiver if KL falls; stops when no move helps or after 3 x layers iterations. Calibrated once per model and budget on seed 42's first 0.25M training tokens | no | `m` = 5% or 10% of K / layers | new |
| `attribution` (reference) | Per token, the K neurons over all layers with the largest `abs(a - b) * abs(dCE/da)`, with CE the clean model's summed next-token loss. The last position has no gradient and falls back to `abs(a - b) / s` | no | none | new |
| `random`, `inverse` | Per layer and token, K / layers neurons at random; the K / layers smallest magnitudes | no | none | new |
| `topk-uniform+corr` | Uniform top-k plus, in each layer, a zero-initialised linear map with bias from the MLP's input to its output, added to the masked MLP's output and trained against KL for the learned arm's steps. Labelled as modifying the model | correction | learning rate 1e-4 or 1e-3 | new |
| `M-dual+corr` | The finished `M-dual` run's thresholds, frozen, plus the same correction at the rate chosen for `topk-uniform+corr` | correction | none | new |
| `M-fixed-x{0.25, 0.5, 1, 2, 4}` | T3's fixed coefficient at that multiple of the multiplier's final value | thresholds | as listed | x0.5, x1, x2 exist |
| `M-fixed-interp` | Fixed coefficient interpolated, in log count against log coefficient, from the five-value sweep to hit K | thresholds | none | new |
| `M-layer` | T3's training with one learned threshold per layer on `abs(a - b)`, kernel width 0.2 in units of the layer's mean magnitude, started as `L-pct` | thresholds | none | new |
| `M-dual-perlayer` | T3's training with one multiplier per layer, each layer's budget K / layers | thresholds | none | new |
| `HC-static` | One hard-concrete gate per neuron, the same at every token: stretch (-0.1, 1.1), temperature 2/3, started so the expected open count is K, the multiplier on the expected count, T3's steps. At inference the K gates with the largest log alpha are kept | gates | learning rate 0.03 or 0.1 | new |
| `M-dual-zero`, `topk-uniform-zero` | `M-dual` and uniform top-k with a dropped neuron at zero | thresholds; no | none | top-k exists on one seed |

---

## 5. Build tasks

Fourteen tasks. Tasks 1 to 9, 13 and the first four sources of Task 12 gate the launch of gates 1 and 2
and are due Thu 19 Nov. Each task
ends with `pytest; echo exit $?` showing 0 for the whole suite, and one commit under the lead author's
name with no co-author line.

**Regression guard for every task that touches `mask.py`:** `tests/test_mask.py` and
`tests/test_mask_run.py` pass unchanged, and a T3 config (`configs/t3/t3-M-dual-K1848-s42.yaml`) still
validates and builds a state dict with the same keys as `runs/t3-M-dual-K1848-s42/checkpoint.pt`.

### Task 1: matched scoring for masks

**Files:** modify `src/lsae/trainables/mask.py`, `src/lsae/evaluation/mask.py`, `src/lsae/run.py`;
tests in `tests/test_mask.py`, `tests/test_mask_run.py`.

**Produces:**
- `NeuronMask.gate_scale: float = 1.0`, multiplying every threshold at inference and in `kept`; ignored by
  top-k kinds. Not part of the state dict.
- `solve_mask_scale(model, mask, rows: np.ndarray, batch_contexts: int, first: int, target: float, tolerance: float = 0.001) -> dict`
  with keys `gate_scale`, `active`; for a non-threshold mask it returns `{"gate_scale": 1.0, "active": <measured>}`.
- `evaluate_mask` adds `active_sd_over_tokens` and `never_active_frac` to what it returns.
- `run.execute` writes `eval_matched` for a `neuron_mask` run whose config has `eval.matched`.
- `scripts/score_masks.py <patterns> --contexts N`: loads each model once, rescored runs get `eval_matched`
  and keep their first evaluation as `eval_first`.

- [ ] Tests: the solved scale brings a threshold mask's count within 0.1% of a target 10% above and 10% below its trained count; the mask's scale is restored after solving; a top-k mask returns scale 1; `final.json` of a tiny mask run holds `eval_matched.solved_on`.
- [ ] Implement, run the suite, commit.

### Task 2: threshold options

**Files:** `src/lsae/config.py` (`ThresholdMask`), `mask.py`; tests in `tests/test_mask.py`.

**Produces:** `ThresholdMask.per: Literal["neuron", "layer"] = "neuron"` and
`ThresholdMask.average_from_step: int | None = None`.
- `per: "layer"`: `threshold` has shape `[layers, 1]`; magnitude is `abs(a - b)` over the layer's mean
  magnitude; `prepare` sets each layer's threshold where the layer keeps `initial_active / layers` per token.
- `average_from_step`: a running mean of `log(threshold)` from that step; `NeuronMask.shipped_threshold()`;
  `use_last_value` as on the dictionary. `final.json` gets `eval_averaged` beside `eval`.

- [ ] Tests: with `per: "layer"` each layer keeps `initial_active / layers` per token on the calibration batch, within one neuron; a training step gives the layer threshold a gradient; the averaged threshold equals the geometric mean of the logged thresholds over the last steps of a short run; a threshold clamped at zero does not break the mean.
- [ ] Implement, run the suite, commit.

### Task 3: untrained selections

**Files:** `config.py` (`TopKLayerMask.score` gains `"random"`, `"inverse"`; `TopKPooledMask.score` gains
`"attribution"`; `TopKLayerMask.seed: int = 0`), `mask.py`; tests in `tests/test_mask.py`.

- [ ] Tests: `random` keeps exactly k per layer and token, differs between two tokens, and repeats for the same seed and batch; `inverse` keeps the k smallest magnitudes; `attribution` keeps exactly K per token and its kept set equals the top K of `abs(a - b) * abs(grad)` computed in the test with autograd on the tiny model; at the last position it equals the scaled-magnitude top K.
- [ ] Implement (the attribution score needs one backward pass through the clean model per batch, outside `no_grad`), run the suite, commit.

### Task 4: static hard-concrete mask

**Files:** `config.py` (new `HardConcreteMask`: `kind: "hard_concrete"`, `initial_active: float`,
`low: float = -0.1`, `high: float = 1.1`, `temperature: float = 2 / 3`), `mask.py`; tests in `tests/test_mask.py`.

**Produces:** parameter `log_alpha` of shape `[layers, neurons]`; in training a sampled gate
`z = clamp(sigmoid((log u - log(1 - u) + log_alpha) / temperature) * (high - low) + low, 0, 1)` and
`out = off + (a - off) * z`; the count is the expected number of open gates,
`sum sigmoid(log_alpha - temperature * log(-low / high))`, as both the estimator and the hard count;
at inference the `round(initial_active)` gates with the largest `log_alpha` are kept at every token.

- [ ] Tests: at the start the expected count equals `initial_active` within 0.5; inference keeps the same neurons at every token and exactly K of them; the KL has a gradient on `log_alpha`; the expected count's gradient is positive everywhere.
- [ ] Implement, run the suite, commit.

### Task 5: linear correction and starting from a checkpoint

**Files:** `config.py` (`NeuronMaskSection.correction: Literal["linear"] | None = None`,
`NeuronMaskSection.train: Literal["mask", "correction"] = "mask"`), `mask.py`,
`src/lsae/data/fused.py` (both passes take `mlp_out: Callable[[int, Tensor, Tensor], Tensor] | None`,
called with the block index, the MLP's input and its output), `src/lsae/training/loop.py`
(`run.init_from` for a mask); tests in `tests/test_mask.py`, `tests/test_fused.py`, `tests/test_mask_run.py`.

- [ ] Tests: with the correction at its zero start, masked logits are identical to the same mask without it; `mlp_out` returning its argument leaves both passes' logits unchanged on GPT-2-shaped and gated tiny models; with `train: "correction"` only the correction's parameters have gradients and the thresholds are unchanged after a step; a mask run with `init_from` starts with the other run's thresholds, scales and off values and does not call `prepare`.
- [ ] Implement, run the suite, commit.

### Task 6: validation points and per-step logs

**Files:** `config.py` (`LogSection.validate_at: list[float] = []`), `loop.py`, `run.py`; tests in `tests/test_training.py`.

**Produces:** `final.json["validation"]`: one `{"step", "kl", "active"}` per fraction of the run's steps,
scored on the config's first `eval.matched.contexts` validation contexts at the training gate.

- [ ] Tests: a 20-step mask run with `validate_at: [0.9, 1.0]` records steps 18 and 20; with the default the key is absent and the run's metrics are identical to the same run before this task (compare two runs in the test, one with an empty list written out).
- [ ] Implement, run the suite, commit.

### Task 7: greedy allocation

**Files:** create `src/lsae/experiments/greedy.py`, `scripts/derive_greedy.py`; tests in `tests/test_greedy.py`.

**Produces:**
`greedy_allocation(cost: Callable[[list[int]], float], start: list[int], move: int, n_max: int, max_iterations: int) -> tuple[list[int], list[dict]]`.
The total is conserved, every entry stays in `[1, n_max]`, and the second value is one record per iteration
(`donor`, `receiver`, `cost_before`, `cost_after`, `accepted`).
`derive_greedy.py --setting ng|nq|nq15 --budget K` writes `topk-greedy-m5` and `topk-greedy-m10` configs
and the allocation's history beside them.

- [ ] Tests: on `cost(k) = sum(w_l / k_l)` with known weights the result's cost is within 1% of the optimum under the same total; the total never changes; a start already at the optimum returns unchanged with one rejected record; no entry leaves `[1, n_max]`.
- [ ] Implement, run the suite, commit.

### Task 8: experiment modules and rules

**Files:** create `src/lsae/experiments/neurons.py`, `src/lsae/experiments/neuron_ablations.py`,
`scripts/derive_neurons.py`; modify `scripts/make_configs.py`; tests in `tests/test_neurons.py`,
`tests/test_neuron_ablations.py`.

**Produces (`neurons.py`):**
- `GPT2`, `QWEN`, `QWEN15`: `t3.Setting` values with the rows of section 3; `SHARES = (0.02, 0.05, 0.10, 0.30, 0.50)`;
  `budget(setting, share) -> int` giving section 3's table exactly.
- `config(arm: str, setting, budget: int, seed: int, **options) -> dict`, named `<prefix>-<arm>-K<K>-s<seed>`.
- `gate1_static_configs()`, `gate1_derived_configs(runs_dir)`, `gate3_configs(best: list[str])`.
- `UNTRAINED`, `REFERENCES`, `MODIFYING`: the arm sets of section 2.
- `lead(finals, arm, competitor, setting, budget) -> dict | None` with `by_seed`, `mean`, `standing` in
  `{"lead", "fail", "unresolved"}`, read on `eval_matched`.
- `best_untrained(finals, setting, budget) -> str | None`.
- `gate1(finals) -> dict` and `gate3(finals) -> dict`, each with `outcome` in
  `{"pass", "fail", "unresolved", None}` and a row per model and budget.

**Produces (`neuron_ablations.py`):** `configs()`, `derived_configs(runs_dir)`, `within(finals, ablation, budget) -> bool | None`,
`reading(finals) -> dict` with `stops: list[str]`.

- [ ] Tests on config shape: every config validates; `budget` reproduces the table; an `M-dual` config at an existing budget differs from T3's only in name, test, `log`, `eval` and `average_from_step`; `M-dual-perlayer` has one objective term per layer on `active_l<i>` with target K / layers; `M-layer` differs from `M-dual` only in `mask.per`.
- [ ] Tests on rules, with synthetic finals: a lead of 31% in every seed is `"lead"`; 35%, 35%, 28% is `"unresolved"`; a mean of 14% is `"fail"`; gate 1 passes with three leading budgets on both models, fails with three failing budgets on one, and is `None` while a cell is missing; an off-target cell is not read; the attribution arm is never the best untrained arm; `within` needs both budgets.
- [ ] Implement, run the suite, commit.

### Task 9: tables

**Files:** `scripts/tables.py` (`neurons`, `neuron-ablations`), reading `t3`, `t3q`, `ng`, `nq`, `nq15` runs together.

- [ ] `neurons`: per model, one row per arm and budget (seeds, realised count, KL with spread, loss increase, never-active share, lead of `M-dual` over it by seed); the best untrained arm per budget; the budget at which each arm's KL first falls under 0.1 nats, interpolated in log share, or "none"; `M-dual` as a share of the attribution reference's KL; the validation points and whether any cell doubled its steps; the gate's outcome line from `neurons.gate1` or `gate3`.
- [ ] `neuron-ablations`: each ablation against the full method at both budgets; the fixed-coefficient sweep with realised counts and each value's miss from K; the run-count line (multiplier: 1 run; fixed coefficient: the sweep's 5 plus `M-fixed-interp`, with that run's miss); the learned allocation by layer; rank agreement of thresholds between seeds.
- [ ] Generate both on the existing T3 runs after Task 1's rescoring, and check three numbers by hand against `reports/archive/2026-11-12-t3.md`.

### Task 10: price read on neurons

**Files:** create `src/lsae/evaluation/prices.py`; modify `scripts/reads.py` (`price-neurons`),
`scripts/tables.py` (`neuron-prices`); tests in `tests/test_prices.py`.

**Produces:** `neuron_prices(model, mask, tokens, batch_contexts, first, band: float = 0.1, min_band_tokens: int = 200, min_tokens: int = 100) -> dict`
with, per neuron, two quantities taken in the masked model:
- `marginal` (the rule's estimator): the mean of `-dKL/da_i * (a_i - b_i)` over the neuron's band tokens,
  the scored tokens where its magnitude is within `band` (relative) of its gate. The gate is its threshold
  times the common scale, or under top-k the layer's k-th largest magnitude at that token. The gradient is
  that of the context's summed KL to the unmodified model with respect to the neuron's value in the masked
  pass (`a_i` where kept, `b_i` where dropped). It is the first-order KL saved per token by keeping the
  neuron there. A neuron is read only with `min_band_tokens` or more band tokens.
- `h` (reported, no rule; SAE stage 1's estimator carried over): the mean, over tokens where the neuron is
  kept, of `0.5 * (dCE/da_i * (a_i - b_i))**2`, for neurons kept on `min_tokens` or more.

and, over the neurons read, the 10th, 50th and 90th percentiles of each, the 90th-over-10th ratio, the
number of neurons read, and the share with a `marginal` at or under zero.
`exact_toggle(model, mask, tokens, neurons, band, ...) -> dict`: for each listed neuron, the exact change in
KL to the unmodified model per band token when its keep decision is flipped on its band tokens (kept to
dropped and dropped to kept, signed as the KL saved by keeping), one neuron at a time.

- [ ] Tests: `marginal` and `h` match values computed in the test with autograd on the tiny model; band tokens are exactly those within the band of the gate, for a threshold mask and for per-layer top-k; `exact_toggle` matches two direct forward passes with that neuron's decision flipped on its band tokens; a neuron with fewer than `min_band_tokens` band tokens is not read; with a 90th percentile above zero and a 10th at or under zero the ratio is `inf`.
- [ ] Implement, run the suite, commit.

### Task 11: downstream pilot

**Files:** `config.py` (`off_value` gains `"counterfactual"`), `mask.py` (`masked_logits(tokens, counterfactual=...)`),
create `scripts/mib_pilot.py`; tests in `tests/test_mask.py`.

- [ ] Tests: with a counterfactual batch equal to the clean batch, logits equal the unmasked model's at any budget; with every neuron kept they equal the clean run's; with none kept they equal the counterfactual run's.
- [ ] Before writing `mib_pilot.py`, read MIB's task files and scoring code and record in the pilot's note: the metric, the definition of circuit size it would use for a neuron mask, and the licence. Use its data and scoring unchanged.

### Task 12: source checks for published baselines

- [ ] For each of CATS, TEAL, the linear correction of Shabalin and Piotrowski, the hard-concrete gate of Louizos et al., EAP-IG and Edge Pruning: read the method section of the source, and write in `reports/data/2026-11-baseline-sources.md` the definition as published, the definition in section 4, and each difference.
- [ ] Where a difference would weaken a baseline (for example a correction with a different input or rank), change the arm to the published form in a commit of its own, before that arm's first run, and list it under deviations.

### Task 13: a collector that outlives the session

**Files:** create `scripts/remote/collect.sh`.

**Produces:** `nohup caffeinate -i bash scripts/remote/collect.sh <label> [--read "<command>"] > logs/collect-<label>.log 2>&1 &`.
Every ten minutes, for each finished machine with the label: run the optional read on the machine, fetch
results and checkpoints, confirm on the laptop every run's `final.json`, `checkpoint.pt` and the read's
output file, and only then destroy it. On a failed read it fetches the checkpoints, leaves the machine to
its deadline and writes `ALERT`. It ignores `SSH FAILED` lines and stops when no machine with the label is live.

- [ ] Dry run: `LSAE_DRY=1` prints the commands for a ledger with one finished and one working machine and destroys nothing.
- [ ] First real use is the timing pilot (Task 14), which is one machine and under $1.

### Task 14: timing pilot on Qwen2.5-1.5B (needs a yes; cap $5)

- [ ] One machine. Check that the 1.5B and 0.5B tokenizers encode 100 held-out contexts identically. Run `nq15-M-dual-K12544-s42` for 500 steps at 8 contexts; on an out-of-memory error, at 4.
- [ ] Record seconds per step, peak memory, the neuron counts, and the count and KL at step 500. Replace the 1.5B figures of section 7 with them, and apply gate 3's seed and shrink rules.

---

## 6. Gates

Dates are the source's. A gate's launch needs the lead author's yes on the estimate in section 7.

### Gate 1: does the gain survive strong baselines? (launch by 20 Nov, read 25 Nov, cap $30)

**Models and budgets:** GPT-2 small and Qwen2.5-0.5B, five budgets, three seeds.

| Block | Runs | Notes |
|---|---|---|
| `M-dual` at 30% and 50% | 12 trained | T3's settings, `validate_at: [0.9, 1.0]`, per-step logs |
| Convergence check at 5% | 2 trained | `M-dual` seed 42 on each model with validation points; the existing runs' cells double their steps only if this fails |
| Rescore existing `M-dual` | 18 scorings | checkpoints uploaded from the laptop |
| Untrained arms | 9 arms x 5 budgets x 3 seeds x 2 models = 270 scorings | uniform, pooled, the two contribution rankings, `M-pct`, `L-pct`, `random`, `inverse`, `attribution` |
| `topk-realloc` at 30% and 50% | 12 scorings | derived from the new `M-dual` runs |
| `topk-greedy` | 20 calibrations, then 30 scorings | both values of `m` at seed 42; the better on validation is scored on three seeds |
| `topk-uniform+corr` | 16 trained | 5% and 30%: both rates at seed 42, then two more seeds at the chosen rate |
| `M-dual+corr` | 12 trained | 5% and 30%, three seeds, the chosen rate |
| 10M-token never-active read | 12 scorings | GPT-2 only: `M-dual` and the best untrained arm at 5% and 30%, three seeds |

**Pass:** `M-dual` leads the best untrained arm at three or more of the five budgets, on both models.
**Fail:** the lead fails at three or more budgets on either model. **Otherwise:** unresolved, and the lead
author decides with the table in hand.

**Reported, no rule:** the budget at which KL falls under 0.1 nats; `M-dual` against the attribution
reference; both correction arms; the never-active shares.

**Early stop:** a fail on 25 Nov stops gates 3 and 4 the same day.

**Output:** `reports/2026-11-25-gate-1.md` in the six-part format; the data behind figure 1 and table 1.

### Gate 2: what produces the gain? (with gate 1, read 25 Nov, cap $15)

**Model and budgets:** GPT-2 small at 5% (K = 1,848) and 10% (K = 3,684), three seeds.

| Ablation | Runs | Reading |
|---|---|---|
| `M-fixed-x1` | 0 new: 6 exist | Already read: it matches the multiplier at equal sparsity. The multiplier's value is the budget in one run |
| `M-fixed-x0.25`, `x4` | 4 (seed 42) | Completes the five-value sweep |
| `M-fixed-interp` | 2 (seed 42) | Does six runs of a penalty land within 1% of K? |
| `M-layer` | 6 | **Stops the direction if within 15%:** the method is learned CATS |
| `M-dual-perlayer` | 6 | If within 15%: the cross-layer budget is not the source. No stop |
| `HC-static` | 8 (both rates at 5%, seed 42; then three seeds at both budgets) | **Stops the direction if within 15%:** it is existing circuit pruning |
| `M-dual-zero` and `topk-uniform-zero` | 6 trained, 4 scorings | Is the gain tied to the mean off value? Read as the lead over top-k under the same off value |

**Price read** (Task 10), on 1M test tokens, at 5%, three seeds, for `topk-uniform` and `M-dual`. The rule
was set by the lead author on 17 Nov, before any read: the optimality condition equalises the price of the
marginal token, the one at a neuron's threshold, and the average price over all kept tokens can differ
widely across neurons even at the exact optimum. So the marginal read decides.
- **Estimator:** `marginal`, the KL change per token for activations within 10% of each gate, over neurons
  with 200 or more band tokens.
- **Prediction, fixed now:** the 90th-over-10th ratio of `marginal` is 10 or more under top-k and under 3
  under learned thresholds. A 10th percentile at or under zero makes the ratio unbounded: that counts as
  10 or more, and as not under 3.
- **Check:** `exact_toggle` on 200 of the neurons read per mask, 40 from each fifth of `marginal`, on
  100,000 test tokens. The read stands only if the rank correlation between `marginal` and the exact
  figure is at least 0.7 in every seed. Below that the prediction is read on the 200 exact figures alone,
  and the report says so.
- **If the prediction holds:** contribution 2 stands. **If the ratio under top-k is already under 3:**
  the one-price argument does not explain the gain, and contribution 2 is cut. **Anything else:** reported
  as mixed, no claim.
- `h`, the average over all kept tokens, is reported beside it with no rule.

**Also logged:** the learned allocation by layer at all five budgets; rank agreement of thresholds between
seeds (Spearman over all neurons, and the overlap of kept sets on 16 fixed contexts).

**Output:** `reports/2026-11-25-gate-2.md`; the data behind figures 2 to 4 and table 3.

### Gate 3: does it hold at scale? (23 Nov to 4 Dec, cap $70)

**Model:** Qwen2.5-1.5B at 5% (K = 12,544) and 30% (K = 75,264).

- **Seeds:** 42, 0, 1 if the timing pilot puts one run at 2 GPU-hours or less; else 42 and 0.
- **Shrink rule:** above 6 GPU-hours a run, only the 5% budget.
- **Arms:** `M-dual` (4 or 6 runs); `topk-uniform`; the two untrained arms with the lowest mean KL on
  Qwen2.5-0.5B at 5% and at 30% (the union if they differ); `topk-uniform+corr` on seed 42 (2 runs, the
  rate chosen in gate 1). `topk-greedy` is calibrated here if it is one of the two.
- **Pass:** a lead over the best untrained arm at both budgets. **Fail:** the lead fails at both.
  **Otherwise:** unresolved.
- **Starts** on 23 Nov whatever gate 1 looks like, and stops on 25 Nov if gate 1 fails.

**Second run, buffer week (11 to 18 Dec), co-author cluster:** Gemma-2-2B against the public Gemma Scope
transcoders at a matched number of active units. Not part of the pass rule. Before it runs, a one-page note
fixes which transcoders, how "active units" are counted on each side, and the reading; that note is
committed first.

**Output:** `reports/2026-12-04-gate-3.md`; the third model column of table 1.

### Gate 4: is the sparse basis useful? (25 Nov to 11 Dec, cap $25)

**Pilot (25 to 28 Nov), GPT-2 small on IOI, MIB's data and metric.** Arms and rule as the lead author set
them on 17 Nov:

| Arm | Mask | Rule |
|---|---|---|
| B, task-trained | Thresholds trained on the task's training split against KL to the full model, dropped neurons at their counterfactual value, T3's settings and 500 steps, at the five budgets | **The pilot's pass rule** |
| A, task-agnostic | The `M-dual` masks of gate 1 at the five budgets; dropped neurons take the counterfactual run's value | Reported beside B, no rule |
| Reference | Uniform top-k and the attribution reference under the same counterfactual replacement | Reported |
| Re-initialised control | Arm B and uniform top-k on a re-initialised GPT-2 small, same task data, at 5%, three seeds | Below |

- **Splits.** MIB's train and test splits stay separate. Thresholds are trained on the train split only.
  The common scale is solved on MIB's validation split where the task has one, else on a tenth of the
  train split held out from training. Every reported number is from the test split, scored once.
- **Yes, if** for arm B the curve of faithfulness against share is monotone and the full-budget point
  reproduces the unmasked model within 1%.
- **Re-initialised control, read with the pilot.** A random model has no task behaviour, so the control is
  read on KL to its own unmasked output on the test split: arm B's lead over uniform top-k there must be
  under half its lead on the trained model. If it is not, the mask is constructing its gain, and the
  pilot's answer is no whatever the curve looks like.
- **Read on 28 Nov.** The lead author confirms the target before any full run.

**If yes (28 Nov to 11 Dec):** IOI, arithmetic and MCQA on GPT-2 small and Qwen2.5-0.5B with MIB's splits,
sizes and scoring unchanged, against EAP-IG, Edge Pruning, attribution top-k and uniform top-k. Baseline
numbers come from MIB's released results where they exist for the same model and task, and from its code
otherwise. **Pass:** level with the best baseline or ahead on two of three tasks on both models.

**If no:** task accuracy under the task-agnostic mask at a fixed share against gate 1's baselines, labelled
in the paper as gate 1 under another metric.

**Controls, run either way:**

| Control | Runs | Pass |
|---|---|---|
| Re-initialised GPT-2 small (`ngr`), task-agnostic: `M-dual` and uniform top-k on OpenWebText at 5%, three seeds | 3 trained, 3 scorings | The lead over top-k is under half of the trained model's |
| Rank agreement of thresholds across seeds | none: gate 2's read | Reported; low agreement is a stated limit |
| Agreement of kept sets with the attribution ranking, per layer | scorings on 16 contexts | Reported |

**Not used as evidence:** automated-interpretability scores, SCR, TPP, steering, latency.

**Output:** `reports/2026-11-28-gate-4-pilot.md`, then `reports/2026-12-11-gate-4.md`.

---

## 7. Cost, re-priced from T3's logs

One GPT-2 mask run is 0.25 GPU-hours and one Qwen2.5-0.5B run 0.42. The all-in rate of the last round was
$0.47 an hour including set-up and reads; $0.50 is used here. The 1.5B figure is a guess of three times the
0.5B run until Task 14 measures it.

| Gate | GPU-hours | Estimate | Cap | Basis |
|---|---|---|---|---|
| 0: timing pilot | 0.5 | $0.50 | $5 | 500 steps on one machine |
| 1 | 30 | $15 | $30 | 42 trained runs (14 h), about 340 scorings at about a minute with the model loaded once (7 h), greedy calibration (8 h), machine set-up (1 h) |
| 2 | 9 | $5 | $15 | 32 trained GPT-2 runs (8 h), price read and scorings (1 h) |
| 3 | 12 to 30 | $6 to $15 | $70 | 6 to 8 runs at 1.3 to 3 h, scorings, one greedy calibration |
| 4 | 4 (pilot with its re-initialised control, and the other controls); full runs unpriced until the pilot | $2 + | $25 | The full comparison is priced in the pilot's report |
| **Total** | | **about $30 to $40 plus gate 4's full runs** | **$145** | |

| Money | USD |
|---|---|
| Credit on 17 Nov, 19:51 UTC | 182.82 |
| Gate caps | 145.00 |
| Reserve | 37.82 |
| Wave 2 of the dead-latent check, if rerun | about 8, from the reserve |

The estimates sit far under the caps. The caps stay as stops; the difference is the room for a doubled
step count, a slow 1.5B run or replaced machines. The final three-seed runs are not priced here: they go to
the co-author cluster, or to the reserve with three models if the cluster slips.

---

## 8. Calendar

| Dates | Work | Read |
|---|---|---|
| Tue 17 to Thu 19 Nov | Tasks 1 to 9, 12 (CATS, TEAL, correction, hard-concrete), 13; Task 14 on a yes | Timing pilot |
| Fri 20 Nov | Launch gates 1 and 2 | |
| Sat 21 to Tue 24 Nov | Derived runs of gates 1 and 2 (correction seeds, re-allocated and greedy scorings, interpolated coefficient); Task 10; price read; draft sections 2, 5, 7 | |
| Mon 23 Nov | Launch gate 3 | |
| **Wed 25 Nov** | | **Gates 1 and 2**; early stop if either fails or stops |
| Wed 25 to Sat 28 Nov | Task 11; gate 4 pilot; gate 4 controls | **28 Nov: pilot**, target confirmed |
| Sat 28 Nov to Fri 11 Dec | Gate 4 full runs or fallback | |
| **Fri 4 Dec** | | **Gate 3**; cluster and Gemma access confirmed or dropped |
| Fri 11 Dec | | **Gate 4** |
| Fri 11 to Fri 18 Dec | Buffer; Gemma-2-2B on the cluster | |
| **Fri 18 Dec** | Code frozen at one commit | **Decision** |

### The decision on 18 Dec

| Result | Route |
|---|---|
| Gates 1, 3 and 4 pass; gate 2 does not stop it | **ICML 2027**, neuron-led, SAE and transcoder legs as controls |
| Gates 1 to 3 pass; gate 4 is the fallback measure or a draw | Lead author's call: ICML at roughly half the odds, or NeurIPS 2027 |
| Gate 1 passes; gate 3 fails | Small-model finding plus the equivalence result: ARR January (4 Jan) or a workshop |
| Gate 1 fails, or gate 2 stops the direction | Drop the neuron leg; ARR January with the control paper |
| Any gate unresolved | Lead author's call, with that gate's table |

### If the route is ICML: 18 Dec to 22 Jan

Final runs on the co-author cluster, three seeds throughout, every headline number re-run from the frozen commit.

| Block | Models | Budgets | Arms |
|---|---|---|---|
| Main result | GPT-2 small, Qwen2.5-0.5B, Qwen2.5-1.5B, Gemma-2-2B | Five on the small models, 5% and 30% on the larger | `M-dual`, every gate 1 baseline |
| Ablations | GPT-2 small, Qwen2.5-0.5B | 5%, 10% | Gate 2's grid, repeated on the second model |
| Price read | All four | 5% | Top-k and learned |
| Downstream | GPT-2 small, Qwen2.5-0.5B, Gemma-2-2B | MIB's sizes | Learned thresholds, MIB's baselines, the controls |
| Controls | No new runs | n/a | SAE stages 2 to 5 and T4 as they stand |

- [ ] 18 Dec: code frozen at one commit.
- [ ] 21 Dec: final runs launched. If the cluster is not available, the main result drops Gemma-2-2B and runs on rented machines from the reserve, with 1.5B the largest model.
- [ ] 4 Jan: all tables generated; no new experiments after this date.
- [ ] 8 Jan: full draft to co-authors.
- [ ] 12 Jan: OpenReview profiles of all six authors checked as complete and current.
- [ ] 14 Jan: abstract registered; author list final; reciprocal reviewer designated.
- [ ] 19 Jan: internal freeze; two co-authors read as hostile reviewers.
- [ ] 22 Jan: paper submitted, with a day in hand.

---

## 9. The paper

**Argument:** a sparsity budget is a constraint with one price, and pricing it by dual ascent matters
exactly where no projection can enforce it: the model's own neurons.

**Working title:** A sparsity budget for the neuron basis: learned thresholds under one price.

### Contributions, in the order the paper states them

| # | Contribution | Evidence | Status on 17 Nov |
|---|---|---|---|
| 1 | Learned per-neuron thresholds on a frozen model, under one cross-layer budget priced in KL, beat training-free masks at equal active neurons | Gates 1 and 3 | 72% to 85% below the best untrained arm on GPT-2 small, 39% to 60% on Qwen2.5-0.5B, at 2% to 10% active. Stronger baselines, higher budgets and scale pending |
| 2 | A diagnostic: the spread of marginal prices under an existing method predicts how much a learned budget can gain | Gate 2's price read | Measured on SAE latents (spread 1.8 to 2.4, and a tie as predicted). Neurons pending |
| 3 | Controls: where a projection exists, dual ascent on one threshold is BatchTopK, and a multiplier lands on budget where a penalty misses | SAE stages 2 to 5; T4; T3's fixed sweep | Established. T3 adds: a fixed coefficient reaches the same KL at the same sparsity but ends 21% to 36% off budget |
| 4 | The sparse neuron basis is usable downstream | Gate 4 | Not started |

T3 already shapes the framing of contribution 1. The gain comes from learning per-neuron thresholds against
the model's output. The cross-layer allocation adds 2% to 5%, and the multiplier adds the budget in one
run, not a better solution. Gate 2 tests the first two statements again with stronger ablations.

### What the paper does not claim

- A new constrained-optimisation method. Gallego-Posada et al. (2022) own the constraint with dual ascent on static gates.
- Better SAE reconstruction than BatchTopK at equal L0. The dead-latent check did not finish, and its pilots point to an untuned baseline at k = 16.
- That BatchTopK cannot be deployed on cross-layer transcoders. One calibrated threshold fixes the published miss.
- Any inference-efficiency claim.
- "First Lagrangian mask for interpretability". DiffMask (2020) and Edge Pruning use multipliers.

### Prior art to concede in one paragraph

Thresholded neurons without training (CATS, TEAL); non-uniform layer allocation (TEAL, WiSparse);
multiplier-enforced sparsity on static gates (Gallego-Posada et al., Edge Pruning); input-dependent masks
with a Lagrangian (DiffMask); neurons as a sparse basis with hand-set top-k (Goodfire, Shabalin and
Piotrowski, Arora et al.). The novelty is the conjunction and the measured effect.

### Outline, figures and tables

ICML 2026 allowed 8 pages of main text; the 2027 call was not posted on 17 Nov.

| Section | Content | Pages | Fed by | Draft |
|---|---|---|---|---|
| 1 Introduction | The budget as a constraint; the one-price argument; figure 1 | 1.0 | Gate 1 | after 25 Nov |
| 2 Setup | Constraint, multiplier, marginal price; when a projection exists; BatchTopK as the one-batch, zero-delay case of dual ascent | 1.0 | Existing derivation | **now** |
| 3 The neuron basis | Method, baselines, table 1 | 2.0 | Gates 1 and 3 | after 4 Dec |
| 4 What produces the gain | Figures 2 to 4 | 1.25 | Gate 2 | after 25 Nov |
| 5 Controls | Tables 2 and 3 | 1.0 | SAE stages, T4, T3's sweep | **now** |
| 6 Downstream | Figure 5 | 1.0 | Gate 4 | after 11 Dec |
| 7 Related work and limits | The concession paragraph; absolute KL; model sizes | 0.75 | Notes in hand | **now** |

| Item | Shows | Source |
|---|---|---|
| Figure 1 | KL against active share, every arm, per model | `tables.py neurons` |
| Figure 2 | Price spread: SAE latents, neurons under top-k, neurons under learned thresholds | SAE stage 1, `neuron-prices` |
| Figure 3 | Ablations: per-layer threshold, per-layer multiplier, static mask, fixed coefficient, zero off value | `neuron-ablations` |
| Figure 4 | Learned allocation across layers, with seed agreement | `neuron-ablations` |
| Figure 5 | Faithfulness against size, with the re-initialised control | Gate 4 |
| Table 1 | Main result at matched share, three seeds, with the transcoder comparison | `neurons` |
| Table 2 | Controls: one threshold against BatchTopK; cross-layer gates | `tables.py scale`, `crosslayer` |
| Table 3 | Runs needed to land within 1% of budget: multiplier, fixed coefficient, quadratic penalty | `neuron-ablations`, `t4` |
| Appendix | Batch-size sweep; dead latents and what the auxiliary loss reaches; the negatives (T5, free gate under KL); cost per arm; all seeds | In hand |

Figures are drawn by a script from the tables' data, added when the first figure is needed.

### Objections to answer in the text

| Objection | Answer | Section |
|---|---|---|
| "CATS with learned thresholds plus Edge Pruning's Lagrangian" | `M-layer`, `HC-static` and the effect size | 4 |
| "A fixed coefficient at the final multiplier gives the same solution" | Conceded: T3 shows it. Table 3 shows what the multiplier saves | 5 |
| "The gain vanishes on models where top-k already works" | The 1.5B and 2B results, and the trend with share | 3 |
| "Sparser is not more interpretable" | Faithfulness against size, not a sparsity curve | 6 |
| "A learned mask can construct the mechanism" | Only thresholds are trained; the re-initialised control | 6 |
| "GPT-2 small is the hard case, not the representative one" | Four models, public transcoders on one | 3 |
| "The SAE result is only a tie" | Stated as a control | 5 |
| "0.2 nats is not a usable model" | The 0.1-nat budget, stated as a limit; the claim stays relative | 3, 7 |

### Submission checklist

- [ ] Main text within the page limit; confirm when the 2027 call posts.
- [ ] Anonymised paper and code; the repository name and the earlier ARR submission are not identifiable.
- [ ] Not under review anywhere else on 22 Jan. An ARR January submission of the same manuscript rules ICML out.
- [ ] Reciprocal reviewer designated at abstract registration, with an accepted paper at a listed venue, and free from 24 Feb to 16 Mar.
- [ ] Impact statement and compute statement written.
- [ ] Tolerance stated wherever the paper says a budget is "hit" (within 1%).

### ICML 2027 rules that bind the calendar

| Rule | Detail |
|---|---|
| Deadlines | Abstract 14 Jan 2027; paper 22 Jan 2027, AoE |
| Reciprocal reviewer | Named at abstract registration; needs an accepted paper at a listed venue by 14 Jan; workshop and short papers do not count |
| Reviewing window | 24 Feb to 16 Mar 2027; a missed or very poor review can get the paper desk rejected |
| Quotas | At most 20 submissions per author; one reviewer covers at most 6; authors on 3 or more papers serve on the programme committee |
| Profiles | Eligibility is read from OpenReview profiles |
| Length and anonymity | 2026's rules: 8 pages, over-length rejected automatically, no links to public repositories. To check when the 2027 call posts |

---

## 10. Risks

Odds are the source's judgment, not a calculation: 5% to 10% for an ICML acceptance from 17 Nov; 30% to
40% if every gate passes.

| Gate | Source's chance | What the repository adds |
|---|---|---|
| 1 Strong baselines | 65% to 70% | Three budgets already lead on both models against T3's controls. Open: greedy allocation, the per-layer threshold, and 30% and 50%, where Qwen's lead was falling (61%, 54%, 41%) |
| 2 Not reduced to a simpler method | about 80% | Per-neuron percentiles and re-allocation are already ruled out. Open: a learned per-layer threshold and a static mask |
| 3 Scale | 45% to 50% | Nothing new |
| 4 Downstream | 45% to 50% | Nothing new |

| Risk | Sign | Response |
|---|---|---|
| The gain shrinks at scale | Gate 3's lead under 30% | Stop the ICML route on 4 Dec; keep the small-model finding |
| A training-free allocation closes the gap | `topk-greedy` or `L-pct` within 15% | Stop on 25 Nov |
| The method reduces to known parts | `M-layer` or `HC-static` within 15% | Stop on 25 Nov |
| The gain is gone at 30% and 50% | Leads only at 2% to 10% | Gate 1 still passes at three budgets; the paper's claim is limited to the low-share regime and says so |
| No convincing downstream use | Pilot fails on 28 Nov | Fallback measure; lead author chooses ICML at lower odds or NeurIPS |
| A baseline is weaker than published | Task 12 finds a difference | Arm changed before its first run, as a deviation |
| Scooped | A learned neuron mask from Goodfire, Transluce, or the ICLR 2027 submissions ReComp and Elastic Decoding | Checked at each read date; cite and differentiate, or move to the controls paper |
| Cluster or Gemma access slips | Not confirmed by 4 Dec | Three models, 1.5B largest, on the reserve |
| Absolute KL too high | No budget under 0.1 nats below 30% active | A stated limit |
| Results lost with a machine | A collector that stops | Task 13; checkpoints fetched with results |

**Fallback venues:** ACL ARR January (4 Jan 2027) with the controls paper; NeurIPS 2027 with the neuron-led
paper; a workshop with either. ARR January and ICML cannot hold the same manuscript.

---

## 11. Decisions

### Made by the lead author on 17 Nov, before any run

| # | Decision | Answer |
|---|---|---|
| 1 | Does the standing rule on project A still hold? | No. The ICML route no longer depends on project A; the decision is read from the gates on 18 Dec. ("No, December is fine": the second half is read here as the December decision date standing.) |
| 2 | Start the build and the timing pilot? | Yes |
| 8 | Which price estimator carries gate 2's prediction? | The marginal read, over neurons with 200 or more band tokens, checked by exact toggling on 200 neurons; the average read is reported beside it |
| 9 | Keep the task-trained arm in the gate 4 pilot? | Yes. The pass rule applies to it; the task-agnostic arm is reported with no rule; the re-initialised control runs inside the pilot; MIB's train and test splits stay separate |

### Made by the lead author on 18 Nov, after gates 0 to 3 and gate 4's pilot

| # | Decision | Answer |
|---|---|---|
| 4 | Gate 4's full comparison against MIB's methods | **Stopped at the pilot.** The pilot (yes by its rule) is the downstream evidence; the route is decided now. |
| 5 | Cluster and Gemma-2-2B | Available from a later date, not yet given. Gemma-2-2B and the final runs wait for it. |
| route | The route, under "any gate unresolved" | **ICML 2027**, with the low-share claim on three models, the IOI pilot as the downstream section, and the controls. |

### Still open

| # | Decision | Needed by |
|---|---|---|
| 3 | Launch gates 1 and 2 at about $20 (caps $45)? | 20 Nov |
| 4 | MIB as the downstream target | 25 Nov |
| 5 | Cluster and Gemma-2-2B access: who runs it, from which date | 4 Dec |
| 6 | The reciprocal reviewer | 12 Jan |
| 7 | Draft the ARR fallback in parallel? Sections 2, 5 and 7 serve both papers | 20 Nov |
| 10 | Rerun wave 2 of the dead-latent check (about $8) or leave the warm-start question closed? The paper does not need it | any time |
| 11 | Gate 3 on three seeds when a run is 2 GPU-hours or less (the source says two seeds) | 23 Nov |

---

## 12. Review focus

The conditions most likely to give a wrong table without failing a test.

1. **An arm scored off budget.** A threshold arm whose solved scale holds on validation but drifts on test.
   Task 8's rule test covers an off-target cell; the table prints the test count beside K for every arm.
2. **Existing and new `M-dual` runs differing by more than the budget.** New runs log every step and
   validate twice; Task 8 asserts the config differs from T3's in nothing that trains.
3. **The attribution reference at positions without a gradient.** Task 3 tests the last position.
4. **A correction that silently trains the mask**, or the reverse. Task 5 tests which parameters move.
5. **A static mask scored at a count other than K.** Task 4 tests that inference keeps exactly K.
6. **A baseline tuned on test rows.** Every choice (greedy's `m`, the correction's rate, `HC-static`'s
   rate) is read from `eval_matched` scored on validation rows by a derive script, never typed.

---

## Sources

- ICML 2027, reciprocal reviewing and submission quotas: https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas (read by the source's author on 17 Nov 2026; not re-read here).
- ICML 2026 author instructions: https://icml.cc/Conferences/2026/AuthorInstructions (the same).
- Project results: `reports/archive/2026-11-12-t3.md`, `reports/archive/2026-11-16-threshold-plan-results.md`, `reports/archive/2026-11-17-dead-latents-interim.md`, and the run directories named above.
- Prior art: the research notes in `.claude/skills/sparsity-budget-experiments/references/`. They record that Shabalin and Piotrowski's paper was read in part; Task 12 reads the method sections before any baseline is run.

## Addendum, 19 Nov: the joint correction test (approved by the lead author on 19 Nov, $5 to $10)

**Question.** Do learned thresholds help once a trained correction is allowed? The first attempt froze the thresholds
and let the count drift 12% to 33% off budget, so it could not answer.

**Arm `M-dual+rcorr-joint`.** Learned per-neuron thresholds (T3's settings, started at per-neuron percentiles) and
the published correction (`y R + x S + b`, R from the identity) trained together from the first step, under the same
multiplier on the count as the learned mask, for the learned mask's steps in that cell. The thresholds keep T3's
learning rate (0.1); the correction takes the rate its pilot chose for that cell, as `topk-uniform+rcorr` did.

**Comparator.** `topk-uniform+rcorr` in the same cell, at the same steps and correction rate (the doubled runs where
the convergence rule doubled the cell).

**Cells.** GPT-2 small at 5% (doubled: 5,000 steps) and 30% (2,500); Qwen2.5-0.5B at 5% (5,000) and 30% (doubled:
10,000, two passes over the training split). Three seeds each: 12 runs. Scored at a matched count like every arm.

**Rule, fixed before any run.**
- **Joint beats top-k + correction** in a cell if its KL is lower in every seed and lower by at least 15% on average
  (the plan's fail threshold), and **leads** if lower by at least 30% in every seed (the plan's lead).
- **The correction becomes part of the method** (the paper's framing changes) if the joint arm beats top-k +
  correction at 5% on both models. 30% is reported beside it with no rule.
- **Otherwise** the correction stays a stronger competitor, as now.

## Addendum, 19 Nov: the drift check (approved by the lead author on 19 Nov, about $1 to $2)

Seen in the training logs of runs already finished, before any run below: on both Qwen models at 30% and 50% the
learned mask's training KL is lowest at about 1% of the steps (end of warm-up) and then rises two to four times
while the rate is high, in every seed, short and doubled runs alike. On GPT-2 at every share and on Qwen at 2% to 10%
it falls to the end. One threshold per layer (`L-pct`), which beats the learned mask from 30% on Qwen, is a point of
the learned mask's own family, so the loss there is one of training, not of the family.

Runs (`neurons.drift_configs()`, `configs/neurons-drift/`): the learned mask on Qwen2.5-0.5B at 30% (K = 35,016),
seed 42, gate 1's settings with one changed: rate 0.01; rate 0.03; kernel width 0.05; 500 steps instead of 5,000
(same warm-up, threshold average over the last 5%). Four runs, one seed: preliminary.

Rule, fixed before any run. The setting read is the one with the lowest validation KL at the end of training among
the four; its test KL at the matched count, seed 42, is compared with `L-pct`'s mean over three seeds (0.1514):
- fixed: at least 30% lower (KL ≤ 0.106);
- gap closed: lower, by less than 30%;
- not fixed: not lower.
Gate 1's learned run at this cell (seed 42: 0.195, doubled 0.197) is reported beside it. For every run, the rise of
the training KL after warm-up (peak over the lowest point) is reported with no rule.

Next, by outcome: fixed or gap closed, a proposal with its estimate for the lead author's yes, the chosen setting on
three seeds at Qwen2.5-0.5B 30% and 50%, Qwen2.5-1.5B 30%, and 5% on both Qwen models (the low-share lead must hold),
the method's rate then chosen per cell on validation. Not fixed: the paper keeps its limit to low shares.

## Addendum, 21 Nov: the rate follow-up (approved by the lead author on 21 Nov, about $4 to $5.50)

After the drift diagnosis (`reports/archive/2026-11-21-drift-diagnosis.md`): the learned mask at threshold rate 0.01, every
other setting as gate 1's, three seeds, in the five Qwen cells: Qwen2.5-0.5B at 5%, 30%, 50% (K = 5,832, 35,016,
58,368) and Qwen2.5-1.5B at 5%, 30% (12,544, 75,264), 5,000 steps (`neurons.rate_configs()`, 14 runs; seed 42 at
0.5B 30% ran in the drift check). Beside them, one run of the momentum test: Qwen2.5-0.5B 30%, seed 42, rate 0.1,
Adam's first moment 0.99 in place of 0.9, 11 snapshots scored at K.

Rule, fixed before any run (`neurons.rate_reading`):
- Per cell, the method's rate is whichever of 0.1 and 0.01 gives the lower mean KL over three seeds at K on the
  validation rows (count solved on the first 400 rows, rows 400 to 1,000 scored; `drift.validation_at_k`). Rate 0.1
  is the runs gate 1 or gate 3 read, doubled where the convergence rule doubled them; rate 0.01 runs 5,000 steps.
- The chosen rate is read against the best untrained arm at that cell (gate 1's untrained set; on Qwen2.5-1.5B the
  arms gate 3 ran) with gate 1's standing: a lead if at least 30% lower KL in every seed, a fail if under 15% on
  average, otherwise unresolved. The re-allocated top-k arm keeps its allocation from the rate-0.1 runs.
- **The high-share limit is lifted** if the chosen rate leads at Qwen2.5-0.5B 30% and 50% and Qwen2.5-1.5B 30%.
  Otherwise the paper keeps its claim to low shares, with the cells that lead named.
- Rate 0.01's cost against rate 0.1 at every cell (mean test KL) is reported, with no rule; the per-cell choice
  protects the low shares.
- The convergence rule is computed for the rate-0.01 runs and reported; a cell it would double is a proposal, not
  run here.
- Momentum: it removes the drift if the matched-count validation curve's peak after its early low is under 1.05
  times that low. Reported with its end KL; one seed, so it changes nothing in the method.

## Addendum, 23 Nov: the fair correction test at Qwen2.5-0.5B 30% (asked for by the lead author on 23 Nov; no run before the cost is approved)

The joint test of 19 Nov ran this cell with the thresholds at rate 0.1, which the drift diagnosis found to be the
failing setting there. This repeats the cell with both arms given the same tuning.

Arms, K = 35,016, seeds 42, 0, 1, 10,000 steps each (the cell's doubled length, as on 19 Nov):
- (a) `M-dual+rcorr-joint` with the thresholds at rate 0.01: thresholds and the published correction trained together.
- (b) `topk-uniform+rcorr`: the published correction on uniform top-k.

Both arms take their correction rate from the same grid, {1e-5, 1e-4, 1e-3} (1e-5 is new; (b)'s pilots at 1e-4 and
1e-3 exist), by the pilot rule used throughout: one 5,000-step pilot per rate on seed 42, the rate with the lowest
validation KL at the end of training kept (`neurons.chosen_rate`). If (b) keeps 1e-4, its three 10,000-step runs
of gate 1 stand; otherwise it is run again at the chosen rate.

Rule, fixed before any run, as on 19 Nov: at a matched count on the test rows, (a) beats (b) if its KL is lower in
every seed and at least 15% lower on average; it leads if at least 30% lower in every seed; otherwise neither. The
learned mask alone at rate 0.01 is reported beside both with no rule. One cell: whatever the outcome, it is a
statement about this cell, and the verdict of 19 Nov at 5% (the correction stays a competitor) stands.

Added on 23 Nov by the lead author, before any run of the fair test: the learned mask alone at rate 0.01 (the three
existing seeds, KL 0.114) is also read against the tuned top-k with the correction, by the same criterion (lower in
every seed and at least 15% lower on average: beats; at least 30% lower in every seed: leads), and reported beside
the joint arm's verdict.

## Addendum, 23 Nov: the rate choice in the remaining cells (approved by the lead author on 23 Nov, cap $4)

The learned mask at rate 0.01, three seeds, in the cells where it has not run: GPT-2 small at 2%, 5%, 10%, 30%, 50%
(K = 732, 1,848, 3,684, 11,064, 18,432) and Qwen2.5-0.5B at 2% and 10% (2,328, 11,664): 21 runs at each cell's base
steps. Same procedure and rule as the addendum of 21 Nov: per cell the rate with the lower mean KL at K on the
validation rows is the method's; it is read against the best untrained arm with gate 1's standing; rate 0.1 is the
runs gate 1 read. Gate 1 is then read again with the chosen rate in every cell and reported beside its first reading.
