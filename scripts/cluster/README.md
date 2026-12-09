# Running the Qwen3-8B and Qwen3-14B experiments on a cluster

This is the instruction for whoever runs these experiments: a person, or Claude Code working for them. It assumes
you have not seen this project before. Read all of it before starting anything.

## The job in one paragraph

The paper compares three ways of keeping only a few MLP neurons per layer of a language model: top-k, a tracked
cut-off, and the paper's method (thresholds trained per neuron), each with a trained linear correction. The lead
author has three-seed results on two small models and one seed on Qwen3-8B and Qwen3-14B from rented GPUs. This job
produces the full tables for the two large models: **72 training runs**, each on one whole GPU of 80 GB or more,
and after each run a short evaluation of the trained model on downstream tasks (question answering benchmarks and
two circuit tasks). You start one script; it checks the machine, runs everything, and uploads the results as it
goes. Nothing is analysed here and nothing needs to be copied by hand.

## The procedure, start to finish

If you are an agent asked to "run the Qwen3-8B and Qwen3-14B experiments", this is the whole job. Do the steps in
order. Each says how you know it is done. The sections below hold the details each step points to.

1. **Read this file to the end.**
2. **Look at the machine and say what you found.** `nvidia-smi` (how many GPUs, 80 GB each, anything on them),
   `df -h .`, and which of `docker`, `apptainer`, `singularity`, `sbatch` exist. If `sbatch` exists and `nvidia-smi`
   shows no GPU, you are on a login node: the runs go through the scheduler ("Under a scheduler"). Ask the person
   you work for only what they alone can supply: the token, and for a scheduler the partition, account and time
   limit. Done when you can name the way you will start it.
3. **Get the code and the token in place.** Clone, or `git pull` in an existing clone while nothing is running.
   The person puts the token in `.env`; check it without showing it: `grep -c '^HF_TOKEN=.' .env` prints `1`.
4. **Start** ("Start"). Done when the check has printed its five `CHECK OK` lines and the script has printed
   `started` (with `foreground` under a scheduler: when `logs/day.log` has a line for each GPU's queue).
5. **Wait, and look about once an hour**: `bash scripts/cluster/start_here.sh status`. Its last line is
   `SUMMARY <N> runs: <a> done, <b> running, <c> failed, <d> stopped, <e> waiting`. A run takes 2.5 to 5 hours, so
   nothing changes in minutes; do not poll more often. If your harness can wake you when a background command
   ends, wait on the file instead of sleeping in the foreground:
   `timeout 6h bash -c 'until grep -q "all queues finished" logs/day.log 2> /dev/null; do sleep 300; done'`.
   Otherwise tell the person when you will look again. Tell them when the first runs finish and whenever a run
   fails.
6. **When the queues have ended with runs `failed` or `stopped`** (nothing `running`, `logs/day.log` ends with
   `all queues finished` or the job is gone): read the end of each failed run's log, act on "When something goes
   wrong", then give the start command again. It repeats only the runs without a `final.json`. Stop repeating a run
   that has failed three times, or twice in the same way on a free GPU, and list it in your report.
7. **Finished** when the last line of `status` is `SUMMARY <N> runs: all done`. Then
   `bash scripts/cluster/start_here.sh save`, check that the last line of `logs/save.log` says `saved`, and send
   what "When it has finished" lists.
8. **If access ends first**, do step 7 for what has finished and say which runs are left.

All 72 runs are wanted, each with its downstream tasks. If time forces a choice, the list's order is the priority:
rows 1 to 3 of the table under "What runs" are 64 and 128 neurons a layer (36 runs), the paper's main comparison;
rows 4 and 5 are 32 and 256 (36 runs), seed 42 first. Do not reorder the list to get there; it is already in that
order.

Decisions that are the lead author's, not yours: leaving runs out, changing their order, fewer training contexts,
GPUs under 80 GB, two runs on one GPU, repeating a run that finished, or leaving out the downstream tasks
(`LSAE_DOWNSTREAM=0`).

## What you need

- A machine with several GPUs of **80 GB or more**, with nothing else running on them. A Qwen3-14B run peaks at 66
  to 71 GiB of GPU memory and a Qwen3-8B run at 46.
- Linux on x86-64, and internet access (about 46 GB of model downloads, and the uploads).
- Docker with the NVIDIA runtime, or Apptainer/Singularity, or none of them (see "No container" below).
- Disk in the checkout's folder: about 130 GB with `LSAE_KEEP_CHECKPOINTS=0` (a checkpoint is then deleted as soon
  as its run's downstream tasks are scored), about 540 GB without it. Nothing reads a checkpoint after that, so
  `LSAE_KEEP_CHECKPOINTS=0` is the sensible choice unless disk is plentiful.
- Host memory: a run holds about 4 GB once it is training and reads the model from disk when it starts. 32 GB per
  GPU is ample. (Not measured as a minimum.)
- A Hugging Face token with write permission, from the lead author. It goes in the file `.env` at the repository
  root as one line, `HF_TOKEN=<the token>`. `.env` is ignored by git. Never print the token, put it in a command
  that is logged, or commit it.

## Start

```bash
git clone -b rewrite/pipeline https://github.com/raymondzmc/Lagrangian-SAE.git lsae && cd lsae
# put the token in .env (one line: HF_TOKEN=...), with an editor
LSAE_KEEP_CHECKPOINTS=0 bash scripts/cluster/start_here.sh
```

That one command does the following, in order, and stops with a message if a step fails:

1. Looks at the machine: every GPU has 80 GB, the disk, the token. A line starting `PROBLEM` stops it.
2. Builds the container (Docker: a small image on `pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime`).
3. Runs the **check**, about 45 minutes the first time: installs the Python environment from the lock file, builds
   the token file (10 minutes), downloads the two models (16 and 30 GB), prepares the downstream tasks' data, then
   for each model trains one short run with scoring and scores the downstream tasks on a few rows, and uploads. It
   must print five lines: `CHECK OK il8 ...`, `CHECK OK downstream il8 ...`, `CHECK OK il14 ...`,
   `CHECK OK downstream il14 ...`, `CHECK OK saving`. If any is missing, nothing else is started; read
   `logs/check.log`.
4. Starts the runs in the background, one queue per GPU, and returns. You can log out. On its GPU each run trains,
   is scored (`final.json`), and then has its downstream tasks scored (`behaviour.json`).

The check is not repeated once it has passed (`logs/check2-passed`). The command can be run again at any time, after
a reboot for example: a run that has its `final.json` is never repeated, and a run that was interrupted starts again
from its first step.

Other commands:

```bash
bash scripts/cluster/start_here.sh status       # one line per run (done, running, failed, stopped, waiting), a SUMMARY line, the last uploads
bash scripts/cluster/start_here.sh save         # upload everything now
bash scripts/cluster/start_here.sh stop         # stop the runs; finished ones are kept
bash scripts/cluster/start_here.sh check        # the check only
bash scripts/cluster/start_here.sh foreground   # as no argument, but stays in this shell until the runs end
```

### Under a scheduler (Slurm and the like)

A batch job ends when its script returns, so use `foreground`, on **one node** with all the GPUs you were given.
A template, to adapt to the site (partition, account, module lines); it has not been run:

```bash
#!/bin/bash
#SBATCH --job-name=lsae-large
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
LSAE_KEEP_CHECKPOINTS=0 bash scripts/cluster/start_here.sh foreground
```

If the job is cut off by its time limit, submit it again: it carries on with the runs that have not finished. The
script uses every GPU the job can see and gives each one a queue.

### No container

`LSAE_ENGINE=host bash scripts/cluster/start_here.sh` runs everything in the current shell with no container. The
script then builds its own Python 3.12 environment in `.venv` with `uv` (installed to `~/.local/bin` if missing).
It needs `git`, `curl` and an NVIDIA driver that runs CUDA 12.6. This is the path that was tested on 9 Dec. Use it
when Docker is not available and building an Apptainer image is not allowed. `LSAE_ENGINE` also accepts `docker`,
`apptainer` and `singularity` to force one of those.

## What runs

The list and its order are made by `scripts/cluster/plan.py` (print it with
`.venv/bin/python scripts/cluster/plan.py`, after the check has built the environment). Three arms (run names
contain `topk`, `cutoff-track` or `joint-cut-track`, which is the method) on two models (`il8` is Qwen3-8B, `il14`
is Qwen3-14B):

| Order | Runs | What |
|---|---|---|
| 1 | 6 | Qwen3-14B, seed 42, at 128 and 64 neurons a layer |
| 2 | 6 + 9 | 128 a layer: Qwen3-14B seeds 0 and 1, then Qwen3-8B seeds 42, 0 and 1 |
| 3 | 6 + 9 | 64 a layer: the same |
| 4 | 6 + 6 | 32 and 256 a layer, seed 42, both models |
| 5 | 12 + 12 | 32 and 256 a layer, seeds 0 and 1, both models |

The full list has 72 runs: three arms, four budgets (32, 64, 128 and 256 neurons a layer), three seeds, two models.
A run named in `scripts/cluster/done.txt` is left out because it finished elsewhere with its downstream scores (none
at the moment). The list is dealt to the GPUs in turn, so the top of the list starts first. If access ends early, whatever has finished
is the most useful part, and every finished run counts.

In a run's name, `K` is the number of neurons kept per token over all layers (128 a layer is `K4608` on Qwen3-8B's
36 layers and `K5120` on Qwen3-14B's 40) and `s` is the seed. Every run has 5,000 updates.

### How long

Measured on an A100 80 GB, from a run's start to its `final.json`: 2.5 to 3.1 hours for Qwen3-8B, about 4.4 for
Qwen3-14B. The downstream tasks add an estimated 20 to 40 minutes a run (not yet measured on these models). All 72
are then about 300 GPU-hours on such cards: about 40 hours on 8 of them, about 75 on 4. The cards of the first
round (5 Dec) were 2.4 times faster than an A100 on Qwen3-8B.

## While it runs

Look with `bash scripts/cluster/start_here.sh status`. Each run of the list is in one of five states:

| State | Meaning |
|---|---|
| `done` | its `final.json` and its `behaviour.json` (the downstream tasks) are written |
| `running` | it has begun and its process is alive (the line ends with its last logged update), or it is trained and scored and its downstream tasks are next or under way |
| `failed` | its queue logged `FAILED` for it since the last start; the reason is at the end of `logs/<run name>.log`, or of `logs/downstream-<run name>.log` if the line says the downstream tasks failed |
| `stopped` | it had begun and has no process now: it was interrupted, and starts again from its first update at the next start |
| `waiting` | not begun |

Files, all under the checkout:

| File | What it holds |
|---|---|
| `logs/check.log` | the check |
| `logs/day.log` | one line per stage, then one line per GPU's queue, then `all queues finished` |
| `logs/queue-gpu<N>.log` | `start`, `done` or `FAILED` for each run of that GPU, with UTC times |
| `logs/<run name>.log` | that run's own output; a failure's traceback is at its end |
| `runs/<run name>/metrics.jsonl` | one line per update: `step`, `kl` (training loss, nats), `active` (neurons kept), `grad_norm` |
| `runs/<run name>/final.json` | written after training and scoring |
| `runs/<run name>/behaviour.json` | the downstream tasks, written last; with it the run is finished |
| `logs/downstream-<run name>.log` | the downstream tasks' own output |
| `logs/save.log` | one line per upload, every 20 minutes |

A healthy run:

- `kl` starts near 5 to 6, falls below 2 within the first 100 steps, and ends between 0.4 and 1.2 (higher for
  fewer neurons a layer).
- `active` stays within a few percent of the `K` in the run's name after the first 100 steps (top-k runs keep
  exactly `K`).
- Single updates with a `kl` of 2 or 3 and a `grad_norm` in the hundreds happen a few times a run and pass within
  an update or two. That is expected; the gradient is clipped.
- After the last update there are 20 to 40 minutes with no new line in `metrics.jsonl` while the run is scored,
  and as long again for its downstream tasks. It is not hung.

For comparison, seed 42 on rented A100s (test KL at exactly K, `eval_matched.kl` in `final.json`):

| Model | Neurons a layer | The method | Tracked cut-off |
|---|---|---|---|
| Qwen3-14B | 128 | 0.5201 | 0.5675 |
| Qwen3-8B | 128 | 0.5390 | (run lost before scoring) |

In a finished run, `eval_matched.gate_scale` is between 0.98 and 1.02 and `peak_memory_gb` is under 72.

## When something goes wrong

| What you see | Likely cause | What to do |
|---|---|---|
| `PROBLEM: N GPUs have under 80 GB` | wrong node type | Move to a node whose GPUs all have 80 GB. Do not edit the check out. |
| `PROBLEM: no HF_TOKEN in .env` | the token file is missing | Ask the lead author for the token. |
| `environment failed` in `logs/check.log` | no internet, or `uv`/`pip` blocked | Fix the network access (a proxy, a login node); the lock file must install unchanged. |
| `token file failed` | the dataset download failed | Read `logs/tokens*.log`; usually the network. Run again. |
| `model download failed` | network, or the disk is full | `df -h .`; the models need 46 GB in `.cache/huggingface` in the checkout. With `LSAE_ENGINE=host`, `HF_HOME` moves that folder to another disk. |
| `CHECK FAILED il14` with `CUDA out of memory` in the named log | something else is on the GPU, or it has under 80 GB | `nvidia-smi`; free the GPU. The run itself fits. |
| `CHECK FAILED saving` | the token cannot write, or Hugging Face is unreachable | Fix the token. Do not start the runs without a working upload unless the lead author agrees to a copy by hand (below). |
| `downstream data differs from the lead author's copy` | a benchmark's files changed upstream since the lead author made the data | Send `logs/downstream-data.log` and `data/behaviour/manifest.json` to the lead author and wait for the answer. Do not edit the expected hashes. |
| `FAILED downstream <run>` in a queue log | read the end of `logs/downstream-<run name>.log` | Give the start command again: with its checkpoint still there, only the downstream tasks are repeated, not the training. |
| `status` says a run's checkpoint is gone | the checkpoint was deleted before the downstream tasks were scored | Tell the lead author; the run would have to be trained again, which is their decision. |
| `FAILED <run>` in a queue log | read the end of `logs/<run name>.log` | Out of memory: another process took the GPU. A hardware error (`CUDA error`, `Xid`): that GPU or node. Then run the start command again; only unfinished runs are repeated. |
| A run failed twice in the same way, with the GPU free | a real bug | Stop repeating it. Send the lead author the last 40 lines of its log. Leave the other runs going. |
| `SAVE FAILED` in `logs/save.log` | a network blip | The next upload, 20 minutes later, sends what this one did not. If it persists: `bash scripts/cluster/start_here.sh save`. |
| The machine rebooted, or the job hit its time limit | | Run the start command again. |
| Hugging Face cannot be reached from the cluster at all | | After the runs: `bash scripts/cluster/run_day.sh pack` writes `results.tgz` (every run's files and the logs, no checkpoints; a few hundred MB). Send that file to the lead author. |
| A run's `kl` rises to several nats and stays there for hundreds of updates, or its `active` falls far below `K` | this is a result, and what the gradient clip is there to prevent | Let it finish. Tell the lead author which run and at which step. Do not restart or change it. |

## Rules

These keep the results usable. If one of them seems to stand in the way, ask the lead author first.

1. **Change nothing that defines a run**: the configs, seeds, learning rates, the clip, the number of contexts, or
   anything under `src/`. A run that trains badly is a measurement. It is reported as it came out.
2. **Leave the list alone**: `scripts/cluster/plan.py` and `scripts/cluster/done.txt` decide what runs and in what
   order.
3. **Delete nothing under `runs/`.** To run a finished run again, ask first.
4. **One copy at a time** in a checkout. Two would train the same runs twice and write to the same folders.
5. **Nothing else on these GPUs** while it runs.
6. **The token stays in `.env`.** Not in a command line, a log, a message or a commit.
7. **Do not commit or push** from the cluster. If the scripts in `scripts/cluster/` or `scripts/remote/` need a
   change to work on this machine (a path, a container flag, a scheduler line), make the smallest one, keep the
   output of `git diff`, and send it with the results.

## When it has finished

`logs/day.log` ends with `all queues finished` and a line for `results.tgz`, and `status` shows every run `done`.
Send the lead author:

- the name of the dataset repository the results went to (the last line of `logs/save.log`; it is
  `<account of the token>/lsae-cluster`, private),
- the output of `bash scripts/cluster/start_here.sh status`,
- the commit (`git rev-parse HEAD`), the GPU model, and how many GPUs were used,
- any run that did not finish, with the last 40 lines of its log,
- the `git diff`, if anything was changed.

If access ends before the list does, send the same things for what has finished. The uploads every 20 minutes mean
nothing finished is lost.

## For the lead author: getting the results back

```bash
hf download <account>/lsae-cluster --repo-type dataset --local-dir .
python scripts/refresh_report.py                                   # the report's generated tables
python scripts/improve_tables.py > plans/2026-11-27-improvement-loop-tables.md
python scripts/paper_tables.py --out Lagrangian-Neural-Mask        # the paper's tables
```

## Where the reasons are

| File | What it explains |
|---|---|
| `scripts/cluster/start_here.sh` | the wrapper: machine check, container, the check, starting the runs |
| `scripts/cluster/run_day.sh` | what runs inside: stages, queues, settings |
| `scripts/cluster/plan.py` | the list of runs and its order |
| `scripts/cluster/save.py` | the upload |
| `src/lsae/experiments/improve.py` | `large_configs()`: every setting of these runs |
| `plans/2026-12-08-large-models.md` | why these runs, what was checked on rented GPUs first, what is still open |
| `plans/2026-11-27-improvement-loop-report.md` | the method, every result so far, the caveats |

What was tested before this was handed over (9 Dec, one rented A100 80 GB, no container): the check end to end for
both models, and short runs of every arm on Qwen3-14B at 128 and 256 neurons a layer. The wrapper's own steps are
covered by `tests/test_cluster_scripts.py` with stand-ins for the GPU tools. Not tested: the Docker and Apptainer
commands with this list, the upload with the new file patterns, the Slurm template, and eight queues at once with
these runs (the first round ran eight queues of Qwen3-8B runs on 5 Dec through this wrapper's Docker path).
