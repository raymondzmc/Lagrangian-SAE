# Sparsity-budget experiments

Code for the experiments that decide what the paper "Lagrangian Dual Ascent for
Improving Sparse Dictionary Learning" can claim. A dictionary (SAE or transcoder) is
trained on LLM activations under an L0 budget enforced by a Lagrange multiplier, and
compared with other ways of setting sparsity under identical conditions.

The plan (tests T1 to T5, their arms and the rules their outcomes are read by) is in
`.claude/skills/sparsity-budget-experiments/`. `STATUS.md` has one line per test.
The code the paper was first written with is at the tag `paper-v1`; nothing from it
is reused here and its results are not relied on.

## The three parts

A run is one YAML file. It names three things that know nothing about each other:

| Part | Where | What it decides |
|---|---|---|
| The thing being trained | `src/lsae/trainables/` | A dictionary (SAE or transcoder at one layer), a mask on the model's own MLP neurons, or a cross-layer transcoder over all MLP layers. Each reports its task loss and counts of active units per token, by name. |
| The sparsity objective | `src/lsae/objectives/` | A list of terms. A term is a penalty on one named count (hinge, linear, quadratic around a target) and the rule that sets its coefficient (constant, ramp, dual ascent, proportional-integral). A target can be a budget or a floor and can move during training. |
| The evaluation | `src/lsae/evaluation/` | For a dictionary: realised L0, explained variance, the model's loss with the reconstruction spliced in, firing frequencies. For a mask: KL from the unmodified model, loss increase, top-1 agreement, active neurons by layer. For a cross-layer transcoder: error and L0 by layer, dead latents. For the toy model: replacement accuracy, the ablation test, what each second-layer latent fires on. |

`src/lsae/training/loop.py` is the only training loop. Each step it asks the trainable
for its loss and counts, asks the objective for the penalty at the current coefficients,
takes one optimiser step, then lets the objective update its coefficients.

An arm of a test is a config. Each test has one module in `src/lsae/experiments/` that
generates its arms, states in its docstring what every arm is and where it departs from
the plan or from a published recipe, and holds its reading rules as functions:

| Test | Module | Arms that wait for another run's result |
|---|---|---|
| T1 controlled grid | `t1.py` (every arm is written as a change to arm A, the paper's method; `tests/test_t1_configs.py` fails if an arm differs from A anywhere its row in the plan does not name) | B, D and E: `scripts/derive_configs.py` |
| T2 allocation | `t2.py`, `allocation.py` | none |
| T3 neuron mask | `t3.py` (two models: `GPT2` and `QWEN` settings) | the learned mask, the fixed-coefficient sweep, the re-allocated top-k: `scripts/derive_t3.py` |
| T4 cross-layer transcoder | `t4.py` | the multiplier arms, each from its own full-length candidates: `scripts/derive_t4.py` |
| T5 toy faithfulness | `t5.py` | the floor arms: `scripts/derive_t5.py` |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"      # versions are pinned; requirements.lock is the full set
.venv/bin/python -m pytest                                 # unit tests, about ten seconds on a laptop
```

The vast.ai command-line client is an optional extra: `uv pip install --python .venv/bin/python -e ".[ops]"`.
Secrets live in `.env`, which git ignores: copy `.env.example` to `.env`, fill in `VAST_API_KEY`, and run
`source scripts/load_env.sh` in the shell that will use the client.

The token file every run reads (303,000 contexts of 1,024 GPT-2 tokens, 1.2 GB):

```bash
.venv/bin/python scripts/build_tokens.py --contexts 303000 --out data/tokens/openwebtext-gpt2-s42.npy
```

CPU smoke test on real GPT-2 small activations, every kind of arm for 8 steps (about
five minutes on a laptop):

```bash
.venv/bin/python scripts/build_tokens.py --contexts 256 --out data/tokens/openwebtext-gpt2-s42-smoke.npy
.venv/bin/python -m pytest -m gpt2
```

## Running

```bash
.venv/bin/python scripts/make_configs.py t4                    # write a test's configs that depend on nothing
.venv/bin/python -m lsae.run configs/t1/t1-A-k16-s42.yaml     # one run; everything it needs is in the file
.venv/bin/python scripts/derive_configs.py --out configs/t1-derived   # T1's arms B, D, E from finished runs
.venv/bin/python scripts/derive_t3.py                          # likewise for T3, derive_t4.py for T4, derive_t5.py for T5
.venv/bin/python scripts/tables.py t1                          # tables and outcomes from runs/ (t1, t1s, t3, t4, t5)
.venv/bin/python scripts/t2_allocation.py --runs runs          # T2, from the finished per-layer runs (--error ce_delta: weighted by model loss)
.venv/bin/python scripts/trajectories.py 't1-A-k16-s*' l0 l0/coef --mean   # a logged quantity over training
.venv/bin/python scripts/check_mask_run.py runs/t3-M-dual-K1848-s42        # re-score a learned mask with TransformerLens hooks
```

T3 also runs on Qwen2.5-0.5B (`make_configs.py t3q`, `derive_t3.py --setting t3q`, `tables.py t3q`). Its token
file is the GPT-2 file's text tokenised again: `scripts/build_tokens.py --from-file ... --tokenizer qwen2.5`.

T5 needs no GPU and no token file: `ls configs/t5/*.yaml | xargs -P 6 -n 1 .venv/bin/python -m lsae.run`
takes a few minutes on a laptop.

## Running on a rented machine

The scripts in `scripts/remote/` take one commit to a rented GPU machine and bring results back.
`.env` never leaves the laptop.

| Script | Where it runs | What it does |
|---|---|---|
| `onstart.sh` | machine, at start-up | Arms a deadline after which the machine destroys itself (`LSAE_MAX_MINUTES`, default 90). |
| `ship.sh <port> <host>` | laptop | Copies the current commit, and only that, to `/workspace/lsae`. Refuses while tracked files are modified. |
| `bootstrap.sh` | machine | Measures the download speed and stops under 100 Mb/s; builds the environment from `requirements.lock`; checks the GPU. |
| `preflight.sh` | machine | Set-up, unit tests, every kind of arm for a few steps on the GPU, the token file, then the timing runs. Stops at the first failed stage. |
| `queue.sh <configs>` | machine | Runs configs one after the other, skipping finished runs, with a UTC time on every line. |
| `fetch.sh <port> <host>` | laptop | Brings back `runs/` (without checkpoints unless asked) and the machine's logs, to `logs/remote/<host>-<port>/`. A finished run already here is never replaced by a different one of the same name. |

| `watch.sh [seconds]` | laptop | Looks at the fleet every ten minutes, fetches and destroys machines whose runs are all verified here, and stops when a run failed, a machine is unreachable or new results have arrived. |

`scripts/fleet.py` does the same for many machines at once and keeps what it rented in
`fleet/ledger.json` (not tracked): `plan` splits configs into queues and sets the deadline,
`rent`, `wait` and `contact` bring machines up and check their deadline and GPU, `launch` ships
the commit and starts `preflight.sh` with a queue, `status` prints one line per machine,
`fetch` brings runs back, `destroy --finished` destroys only machines whose runs are all on
the laptop from the commit that was shipped, `drop --bad` records a host that should not be
rented again, `cost` totals what was spent. `.claude/skills/vast-machines/` says what goes
wrong and how to notice.

`ship.sh` and `fetch.sh` pass `$LSAE_SSH_OPTIONS` to ssh, for example `-F <a config file>` holding the
machine's own known-hosts file. `scripts/estimate_cost.py t1 --queue-log logs/remote/<host>-<port>/queue.log
--price <dollars per hour>` turns the timing runs into GPU-hours and dollars for the whole of T1.

Every config names its token file's sha256, and a run refuses any other file. The file built on a rented
Linux machine and the one built on a laptop are byte-identical for the 256-context case; the 303,000-context
file's hash is the one in `src/lsae/experiments/t1.py`.

A run writes `runs/<name>/`: `config.yaml`, `metrics.jsonl` (every 20 steps: losses,
batch L0, the multiplier and its moving average, dead and dense fractions),
`checkpoint.pt` and `final.json` (evaluation on the held-out split, the share of steps
the multiplier spent at zero and at its cap, its mean over the last 10% of steps, the
token file's hash, the git commit and versions). A finished run is never overwritten
without `--force`.
Nothing is sent to an experiment tracker. (`wandb` appears in the lock file only
because TransformerLens depends on it; this code never imports it.)

## Running the Qwen3-8B and Qwen3-14B experiments on a cluster

One command on a machine with several GPUs of 80 GB or more, `bash scripts/cluster/start_here.sh`, checks the
machine, runs every Qwen3-8B and Qwen3-14B run of the paper's tables and uploads the results as it goes. The
instruction for the person (or Claude Code session) who runs it is `scripts/cluster/README.md`: what the machine
needs, how to start it under a scheduler or without a container, what a healthy run looks like, what to do for each
failure, and what must not be changed.

## What is the same for every T1 arm

GPT-2 small, `blocks.8.hook_resid_pre`, 24,576 latents, the same token file and split,
8 contexts per step for 300,000 contexts, Adam at 5e-4 with a 2,500-step warm-up and a
cosine to 10%, gradient norm clipped at 10, inputs divided by one scalar so their mean
squared norm is 1, a unit-norm decoder, the auxiliary dead-latent loss (512 latents,
coefficient 1/32, dead after 10M tokens), and thresholds calibrated on the first batch
unless the arm is the uncalibrated one. The seed sets the initialisation and the order
of the training contexts, so within a seed all arms start from the same weights and
read the same stream.

## Where this differs from the paper's code

Each is a deliberate change; the old behaviour is described from the code at `paper-v1`.

| Topic | Paper's code | Here |
|---|---|---|
| What a run trains | Five layers at once, sharing one optimiser and one gradient clip | One dictionary per run |
| Position 0 | Included. In GPT-2 small at layer 8 its norm is about 3,090 against 102 elsewhere, so 1 token in 1,024 carried 47% of the summed squared norm (measured on 32 contexts) | Dropped from training, from evaluation and from the spliced runs |
| Evaluation data | 1,000 contexts drawn from the training split with another shuffle seed | A row range of the token file that training never reads |
| Explained variance | Per token, centred on that vector's own mean over dimensions, then averaged | `1 - sum ||y - y_hat||^2 / sum ||y - mean(y)||^2` over the evaluation set |
| Model loss | Not measured | Next-token loss with the reconstruction spliced in, with the clean model and zero-ablation beside it |
| Quadratic term | `rho * phi^2` | `(rho / 2) * phi^2`, as the paper writes it |
| Auxiliary loss | Target carried a decoder bias the auxiliary reconstruction lacked; both sides scaled to unit norm | The published form: squared error on the residual, divided by the residual's variance |
| Threshold calibration | Quantile index that left the first batch at k - 1 | Each latent fires on round(k N / n) of the N calibration tokens; any number of batches |
| Thresholds below zero | Possible | Projected back to zero after each step |
| Decoder norm | Normalised in the forward pass only (Lagrangian), or projected (baseline) | Same for every arm: normalised in the forward pass and reset to unit norm after each step |
| First optimiser step | Learning rate 0 | Learning rate `lr / warmup_steps` |
| Baselines | Different preprocessing per method; the JumpReLU baseline's L0 estimator saw only one side of the threshold | Every arm shares preprocessing and the same two-sided estimator |
| Config errors | Unknown keys dropped silently | Unknown or missing keys stop the run |
| Tracking | Weights & Biases only | Files under `runs/` only |

The reconstruction term of arm A is still the mean squared error per element in the
model's own units, because the published step size and cap of the multiplier are only
meaningful against that scale. Arm C uses Gemma Scope 2's own scale (summed squared
error on unit-mean-squared-norm inputs), as its coefficient requires.

## The other tests

What is shared by the arms of T3, T4 and T5, and where each departs from its source, is
in the docstring of its module (`src/lsae/experiments/t3.py`, `t4.py`, `t5.py`) and, for
changes made to the plan itself, in `STATUS.md`. In short:

- T3 freezes GPT-2 small and trains one threshold per MLP neuron (36,864 of them) against
  the KL from the unmodified model, under one multiplier on the total number of active
  neurons. A dropped neuron takes its mean activation, not zero.
- T4 trains a cross-layer transcoder on all 12 MLP layers (4,096 latents per layer) as
  in Cross-Layer TopK, at about a thirtieth of that paper's tokens.
- T5 trains 32-latent transcoders on a hand-built two-layer model with a known circuit.
