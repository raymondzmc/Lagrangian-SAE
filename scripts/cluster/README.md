# Running the Qwen3-8B and Qwen3-14B experiments on a cluster

This is the instruction for whoever runs these experiments: a person, or Claude Code working for them. It assumes
you have not seen this project before. Read all of it before starting anything.

## 15 December: the last list (read this first)

The 72 runs described below finished on 11 December. What is asked for now is **the last list: 294 runs on four
models**, started with one more word on the same command:

```bash
git pull                                   # in the checkout, while nothing is running
mkdir -p logs
LSAE_PLAN=final nohup bash scripts/cluster/start_here.sh > logs/start.log 2>&1 &
```

Under a scheduler put `LSAE_PLAN=final` before `LSAE_ENGINE=host` in the job script. Give `LSAE_PLAN=final` every
time the start command is given again, or the old list (already finished) is what it looks at. Everything else in
this file holds as written, with these differences:

- **What it runs** (`python scripts/cluster/plan.py --final` prints the list; it is in `logs/configs.txt` once started):

  | Order | Runs | What | About, each, on a card that runs Qwen3-8B in an hour |
  |---|---|---|---|
  | 1 | 36 | Qwen3-14B, the three arms it has no result for: Top-k + Rank-1 Correction (`topk-rcorr-rank1`), Percentile Band (`band-alone`), Top-k Only (`topk-alone`) | 2.6 hours for the 12 that train; 35 minutes for the 24 that train nothing |
  | 2 | 72 + 72 | Qwen3-0.6B and Qwen3-1.7B, all six arms in the large models' recipe (names with `-clip10`) | 15 minutes and 50 minutes for the 48 a model that train; a few minutes for the rest |
  | 3 | 16 | Qwen3-8B, seeds 0 and 1 of the two arms that train nothing | 20 minutes |
  | 4 | 6 | Not part of the main table: Qwen3-8B, the three main arms at rates 1e-5 and 1e-4 (the check of its rate) | 1.4 hours |
  | 5 | 56 | Qwen3-8B, repeats of reported runs (`-ck`, `-ck2`) | 1.4 hours (36 trained in the 11 December job, 12 rank-1); 20 minutes for 8 |
  | 6 | 36 | Qwen3-14B, repeats of the 11 December runs (`-ck`) | 2.6 hours |

  About 280 GPU-hours on such cards: a day and a half on 8 of them. Rows 1 to 3, 5 and 6 are the paper's whole main table:
  on each of the four models, six arms on three seeds at four budgets, 72 runs a model and 288 in all, every one in
  the same recipe and every one with its weights saved. `configs/main-table/MANIFEST.json` names the run of each
  cell.
- **The rate check reads itself.** When the queues end, `scripts/rate_check.py` writes `logs/rate-check.md` and
  `logs/day.log` says `every arm keeps its rate` or `AN ARM MOVES`. If an arm moves, 12 runs are added to the list
  by themselves and `status` shows them `waiting`: give the start command again, as for any runs left. Do not
  choose or change a rate by hand.
- **A repeat is not a mistake.** On Qwen3-8B and Qwen3-14B the reported runs were collected without their trained
  weights. Each repeat is the same config under a new name (`-ck`), run so that its checkpoint can be kept; the
  manifest's `repeats` field names the run it repeats. Do not skip one because a run with a similar name has
  finished.
- **Every run's checkpoint is uploaded, and that is the point of the list.** After a run's downstream tasks are
  scored, its folder goes to the dataset repository with its `checkpoint.pt`, the upload is checked (the file is
  there at its full size), and only then is the local checkpoint deleted. The queue's log says
  `checkpoint saved <run>`. If it says `CHECKPOINT NOT SAVED <run>`, the checkpoint is still in `runs/<run>/`:
  read the end of `logs/save.log`, do **not** delete it, and give `bash scripts/cluster/start_here.sh save` once
  the cause is gone (that sends every checkpoint still on the disk). Tell the person at the first such line: the
  usual cause is the token's permission. All checkpoints together are about 720 GB (8.4 GB for a Qwen3-14B run,
  4.8 for Qwen3-8B, 1 or less for the small models); the account's private storage had 880 GB free on 15 December, so the last of them may meet the limit.
  If the private repository refuses a checkpoint for the storage limit, that checkpoint goes instead, with the
  run's config and results only, to the public repository `<account>/lsae-checkpoints` (the lead author's decision;
  `logs/save.log` then says `the private repository is full`). Tell the person if that line appears.
- **Disk.** With uploads working the checkout needs about 150 GB. If uploads fail, checkpoints stay and it grows to
  about 650 GB; a run is still not started with under 20 GB free.
- **Memory on the GPU.** Qwen3-14B's rank-1 runs peak at 68 GiB (measured on an 80 GB H100 on 15 December).
- **The machine check** is not repeated if it passed before on this checkout. The two small models (1.5 and 4 GB)
  are downloaded with the others.
- **Finished** when `status` shows `SUMMARY 294 runs: all done` and no `CHECKPOINT NOT SAVED` line is left
  unresolved in `logs/queue-gpu*.log`. Then `bash scripts/cluster/start_here.sh save`.
- **To load a saved model later**, on any machine with the repository:
  `python scripts/load_saved.py --model Qwen3-8B --arm "Lagrangian Mask" --neurons 64 --seed 42` (it finds the
  run in the manifest, downloads `runs/<run>/` if it is not there, and loads it); `python scripts/load_saved.py --list`
  shows, for all 288 cells, which are stored.

In the rest of this file, "72 runs" and the table under "What runs" describe the first list.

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
order. Each says how you know it is done. The sections below hold the details each step points to. "The person" is
whoever you work for; they pass things on to the lead author.

1. **Read this file to the end.**
2. **Look at the machine and say what you found.** `nvidia-smi` (how many GPUs, 80 GB each, anything on them),
   `df -h .`, `free -g`, and which of `docker`, `apptainer`, `singularity`, `sbatch` exist. If `sbatch` exists and
   `nvidia-smi` shows no GPU, you are on a login node: the runs go through the scheduler ("Under a scheduler"). Ask
   the person only what they alone can supply: the token, and for a scheduler the partition, account and time
   limit. Done when you can name the way you will start it.
3. **Get the code and the token in place.** Clone, or `git pull` in an existing clone while nothing is running.
   The person puts the token in `.env`; check it without showing it: `grep -c '^HF_TOKEN=.' .env` prints `1`. Then
   `chmod 600 .env`.
4. **Start** ("Start"). The command takes about 45 minutes before it returns, longer than a tool call may last, so
   run it detached and read its output from the file:
   `mkdir -p logs; nohup bash scripts/cluster/start_here.sh > logs/start.log 2>&1 &`.
   Done when `logs/start.log` shows the check's five `CHECK OK` lines and then `the queues are running`. If it ends
   with `Nothing was started` or `the runs did not start`, read the lines above that.
5. **Keep notes** in `logs/NOTES.md` from the start: how you started it (engine, variables, a scheduler's job id),
   each failure and what you did about it. A later session, yours or another's, begins by reading that file.
6. **Wait, and look about once an hour**: `bash scripts/cluster/start_here.sh status`. Read the two lines that
   start with `SUMMARY` and `DRIVER`. A run takes 3.5 to 6 hours, so nothing changes in minutes; do not poll more
   often. If your harness can wake you when a background command ends, wait on the file:
   `timeout 6h bash -c 'until grep -q "all queues finished" logs/day.log 2> /dev/null; do sleep 300; done'`.
   Otherwise tell the person when you will look again. Tell them when the first runs finish and whenever one fails.
7. **When `DRIVER not running` appears and the summary is not `all done`**, the driver has ended (its list is
   through, a time limit cut it, or the machine restarted). Read the end of each `failed` run's log and act on
   "When something goes wrong". Then give the start command again: it trains only the runs without a `final.json`
   and scores the downstream tasks of those without a `behaviour.json`. A `failed` line shows the attempt number;
   earlier attempts' logs are in `logs/history/`. A run that has failed three times, or twice in the same way on a
   free GPU, goes on a line of its own in `logs/skip.txt`: it is then not started again and shows as `set aside`.
   Tell the person which and why.
8. **Finished** when the summary is `SUMMARY 72 runs: all done` (or every run is `done` or `set aside`). Then
   `bash scripts/cluster/start_here.sh save`, which must print `saved to the private dataset repository` and the
   repository's name. That upload carries everything ("When it has finished"); tell the person it is done.
9. **If access ends first**, do step 8 for what has finished and say which runs are left.

All 72 runs are wanted, each with its downstream tasks. If time forces a choice, the list's order is the priority:
rows 1 to 3 of the table under "What runs" are 64 and 128 neurons a layer (36 runs), the paper's main comparison;
rows 4 and 5 are 32 and 256 (36 runs), seed 42 first. Do not reorder the list to get there; it is already in that
order.

Decisions that are the lead author's, not yours: leaving runs out (other than setting aside one that keeps
failing), changing their order, fewer training contexts, GPUs under 80 GB, two runs on one GPU, repeating a run
that finished, or leaving out the downstream tasks (`LSAE_DOWNSTREAM=0`).

## What you need

- A machine with several GPUs of **80 GB or more**, with nothing else running on them. A Qwen3-14B run peaks at 66
  to 71 GiB of GPU memory and a Qwen3-8B run at 46.
- Linux on x86-64, and internet access from where the runs execute (about 46 GB of model downloads, the benchmark
  data, and the uploads).
- Docker with the NVIDIA runtime, or Apptainer/Singularity, or none of them (see "No container" below).
- Disk in the checkout's folder: about 130 GB. A run's checkpoint (5 to 8.4 GB) is deleted as soon as its
  downstream tasks are scored, since nothing reads it after that; `LSAE_KEEP_CHECKPOINTS=1` keeps them all and needs
  about 540 GB. A run is not started with under 20 GB free.
- Host memory: **about 64 GB per GPU**. A run builds its model in host memory before moving it to the GPU (up to
  60 GB for a minute for Qwen3-14B), then holds about 4 GB. The queues start two minutes apart so that the loads
  do not coincide. Under a scheduler, ask for that much.
- A Hugging Face token with write permission, from the lead author. It goes in the file `.env` at the repository
  root as one line, `HF_TOKEN=<the token>`. `.env` is ignored by git. Never print the token, put it in a command
  that is logged, or commit it. The uploads use the token of `.env` even if another `HF_TOKEN` is set in the shell,
  so that the results reach the lead author's account.

## Start

```bash
git clone -b rewrite/pipeline https://github.com/raymondzmc/Lagrangian-SAE.git lsae && cd lsae
# put the token in .env (one line: HF_TOKEN=...), with an editor; then: chmod 600 .env
mkdir -p logs
nohup bash scripts/cluster/start_here.sh > logs/start.log 2>&1 &
tail -f logs/start.log        # and logs/check.log for the check's own output
```

`bash scripts/cluster/start_here.sh` typed plainly does the same and keeps the terminal for about 45 minutes, until
the queues are running; after that it needs no terminal.

The command does the following, in order, and stops with a message if a step fails:

1. Looks at the machine: every GPU has 80 GB, the disk, the host memory, the token. A line starting `PROBLEM` stops
   it; a line starting `WARNING` does not, so read those.
2. Builds the container (Docker: a small image on `pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime`).
3. Runs the **check**, about 45 minutes the first time: installs the Python environment from the lock file, builds
   the token file (10 minutes), downloads the two models (16 and 30 GB), prepares the downstream tasks' data, then
   for each model trains one short run with scoring and scores the downstream tasks on a few rows, and uploads. It
   must print five lines: `CHECK OK il8 ...`, `CHECK OK downstream il8 ...`, `CHECK OK il14 ...`,
   `CHECK OK downstream il14 ...`, `CHECK OK saving`. If any is missing, nothing else is started; read
   `logs/check.log`.
4. Starts the runs in the background, one queue per GPU, waits until the queues have begun, prints
   `the queues are running`, and returns. You can log out. On its GPU each run trains, is scored (`final.json`),
   and then has its downstream tasks scored (`behaviour.json`).

The check is not repeated once it has passed (`logs/check2-passed`). After a reboot, a time limit or a failure,
give the same command again: a run that has its `final.json` is never trained again, and a run that was interrupted
starts again from its first update. While the runs are going the command refuses to start a second copy and says
so; that refusal is harmless.

Other commands:

```bash
bash scripts/cluster/start_here.sh status       # one line per run, then a SUMMARY line, a DRIVER line, the last uploads
bash scripts/cluster/start_here.sh save         # upload everything now
bash scripts/cluster/start_here.sh stop         # stop the runs on this machine; finished ones are kept
bash scripts/cluster/start_here.sh check        # the check only (refused while the runs are going)
bash scripts/cluster/start_here.sh foreground   # as no argument, but stays in this shell until the runs end
```

Settings, as environment variables on the start command: `LSAE_KEEP_CHECKPOINTS=1` to keep checkpoints (above);
`LSAE_GPUS="0 1 2"` to use only those GPUs (to leave out one that is broken or too small); `LSAE_ENGINE` (below).
The way of running chosen at the first start is remembered in `logs/engine`, so the short commands need not be
told it again.

### Under a scheduler (Slurm and the like)

A batch job ends when its script returns, so use `foreground`, on **one node**. A template, to adapt to the site
(partition, account, GPU count, the constraint that selects 80 GB GPUs); submit it from the repository root. It has
not been run:

```bash
#!/bin/bash
#SBATCH --job-name=lsae-large
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
LSAE_ENGINE=host bash scripts/cluster/start_here.sh foreground
```

- Ask for 64 GB of memory and 4 CPUs per GPU.
- The script uses the GPUs the scheduler gave the job (`CUDA_VISIBLE_DEVICES`), one queue each.
- `status` and `save` work from the login node (same file system). `stop` there stops nothing: cancel the job
  (`scancel <job id>`).
- When a time limit cuts the job, the runs in progress are lost (up to 5 hours of each GPU's work) and start again
  in the next job. Ask for the longest limit you can, and submit again each time `status` shows
  `DRIVER not running` with runs left. With 4 GPUs the whole list is 75 to 85 hours.

### No container

`LSAE_ENGINE=host bash scripts/cluster/start_here.sh` runs everything in the current shell with no container. The
script then builds its own Python 3.12 environment in `.venv` with `uv`. It needs `git`, `curl` and an NVIDIA
driver that runs CUDA 12.6. This is the path that was tested on 9 Dec, and the one to use when Docker is not
available or building an Apptainer image is not allowed. It writes outside the checkout: `uv` itself to
`~/.local/bin`, its Python to `~/.local/share/uv`, and about 10 GB of packages to `~/.cache/uv`
(`UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` move the last two if the home directory is small). `LSAE_ENGINE` also
accepts `docker`, `apptainer` and `singularity` to force one of those.

## What runs

The list and its order are made by `scripts/cluster/plan.py`; once the runs have been started it is in
`logs/configs.txt`, one config a line. Three arms (run names contain `topk`, `cutoff-track` or `joint-cut-track`,
which is the method) on two models (`il8` is Qwen3-8B, `il14` is Qwen3-14B):

| Order | Runs | What |
|---|---|---|
| 1 | 6 | Qwen3-14B, seed 42, at 128 and 64 neurons a layer |
| 2 | 6 + 9 | 128 a layer: Qwen3-14B seeds 0 and 1, then Qwen3-8B seeds 42, 0 and 1 |
| 3 | 6 + 9 | 64 a layer: the same |
| 4 | 6 + 6 | 32 and 256 a layer, seed 42, both models |
| 5 | 12 + 12 | 32 and 256 a layer, seeds 0 and 1, both models |

The full list has 72 runs: three arms, four budgets (32, 64, 128 and 256 neurons a layer), three seeds, two models.
A run named in `scripts/cluster/done.txt` is left out because it finished elsewhere with its downstream scores (none
at the moment). The list is dealt to the GPUs in turn, so the top of the list starts first. If access ends early,
whatever has finished is the most useful part, and every finished run counts.

In a run's name, `K` is the number of neurons kept per token over all layers (128 a layer is `K4608` on Qwen3-8B's
36 layers and `K5120` on Qwen3-14B's 40) and `s` is the seed. Every run has 5,000 updates.

### How long

Measured on an A100 80 GB, from a run's start to its `final.json`: 2.5 to 3.1 hours for Qwen3-8B, about 4.4 for
Qwen3-14B. The downstream tasks add 12 minutes to a Qwen3-8B run (measured) and somewhere between 20 minutes and
an hour to a Qwen3-14B run (not measured in one go with the batch size now used). All 72 are then 290 to 330
GPU-hours on such cards: 40 to 45 hours on 8 of them, 75 to 85 on 4. The cards of the first round (5 Dec) were 2.4 times faster
than an A100 on Qwen3-8B.

## While it runs

Look with `bash scripts/cluster/start_here.sh status`. Each run of the list is in one of six states:

| State | Meaning |
|---|---|
| `done` | its `final.json` and its `behaviour.json` (the downstream tasks) are written |
| `running` | it has begun and the driver is alive: it is training (the line ends with its last logged update), being scored, or having its downstream tasks scored |
| `failed` | its queue logged `FAILED` for it since the last start; the line gives the attempt number and the log to read |
| `stopped` | it had begun and the driver is not alive: it was interrupted. The next start trains it again from its first update, or only scores its downstream tasks if it already has its `final.json` |
| `set aside` | it is named in `logs/skip.txt` and is not started |
| `waiting` | not begun (a run also shows `waiting` for its first minutes, while it loads its model) |

Then two lines. `SUMMARY` counts the states, or says `all done`. `DRIVER alive` means the runs are being driven
now, from this machine, a container or another node on the same file system (the driver touches `logs/day.alive`
every minute); `DRIVER not running` means nothing is, and the start command is what continues.

Files, all under the checkout:

| File | What it holds |
|---|---|
| `logs/start.log` | the start command's own output, if you started it as above |
| `logs/check.log` | the check |
| `logs/day.log` | one line per stage, then one line per GPU's queue, then `all queues finished` |
| `logs/queue-gpu<N>.log` | that GPU's runs in order: `start`, `done` or `FAILED`, then `start downstream`, `done downstream` or `FAILED downstream`, with UTC times (`skip` for a run already trained) |
| `logs/<run name>.log` | that run's own output; a failure's traceback is at its end |
| `logs/downstream-<run name>.log` | the downstream tasks' own output |
| `logs/history/` | the logs of earlier attempts and earlier starts |
| `runs/<run name>/metrics.jsonl` | one line per update: `step`, `kl` (training loss, nats), `active` (neurons kept), `grad_norm` |
| `runs/<run name>/final.json` | written after training and scoring |
| `runs/<run name>/behaviour.json` | the downstream tasks, written last; with it the run is finished |
| `logs/save.log` | one line per upload, every 20 minutes, with the repository's name |

A healthy run:

- `kl` starts near 5 to 6, falls below 2 within the first 100 steps, and ends between 0.4 and 1.2 (higher for
  fewer neurons a layer).
- `active` stays within a few percent of the `K` in the run's name after the first 100 steps (top-k runs keep
  exactly `K`).
- Single updates with a `kl` of 2 or 3 and a `grad_norm` in the hundreds happen a few times a run and pass within
  an update or two. That is expected; the gradient is clipped.
- After the last update there are 20 to 40 minutes with no new line in `metrics.jsonl` while the run is scored,
  and then 10 minutes to an hour for its downstream tasks. It is not hung.

For comparison, seed 42 on rented A100s (test KL at exactly K, `eval_matched.kl` in `final.json`):

| Model | Neurons a layer | The method | Tracked cut-off |
|---|---|---|---|
| Qwen3-14B | 128 | 0.5201 | 0.5675 |
| Qwen3-14B | 64 | 0.6616 | 0.7020 |
| Qwen3-8B | 128 | 0.5390 | (run lost before scoring) |

In a finished run, `eval_matched.gate_scale` is between 0.98 and 1.02 and `peak_memory_gb` is under 72.

## When something goes wrong

| What you see | Likely cause | What to do |
|---|---|---|
| `PROBLEM: N GPUs have under 80 GB` | wrong node type, or a mixed node | Move to a node whose GPUs all have 80 GB, or name the large ones with `LSAE_GPUS`. Do not edit the check out. |
| `PROBLEM: no HF_TOKEN in .env` | the token file is missing | Ask the person for the token. |
| `the runs are already going in this checkout` | a second start while the first is alive | Nothing to do: look with `status`. If the driver really is gone (a killed job), the message clears within 3 minutes, or use `stop`. |
| `environment failed` in `logs/check.log` | no internet where the runs execute, or the package index is blocked | The lock file must install unchanged; fix the network access. |
| `token file failed` | the dataset download failed | Read `logs/tokens*.log`; usually the network. Start again. |
| `model download failed` | network, or the disk is full | `df -h .`; the models need 46 GB in `.cache/huggingface` in the checkout. With `LSAE_ENGINE=host`, `HF_HOME` moves that folder to another disk. |
| `downstream data failed` | a benchmark could not be downloaded | Read `logs/downstream-data.log`; usually the network. Start again. |
| `downstream data differs from the lead author's copy` | a benchmark's files changed upstream since the lead author made the data | Send `logs/downstream-data.log` and `data/behaviour/manifest.json` to the lead author and wait for the answer. Do not edit the expected hashes. |
| `CHECK FAILED il8` or `il14`, `CUDA out of memory` in the named log | something else is on the GPU, or it has under 80 GB | `nvidia-smi`; free the GPU. The run itself fits. |
| `CHECK FAILED downstream ...` | read the lines printed under it | If it is `CUDA out of memory` with the GPU otherwise free, send those lines to the lead author: this step was first run at this size on 9 Dec. |
| `CHECK FAILED saving` | the token cannot write, or Hugging Face is unreachable | Fix the token. The runs are not started without a working upload. |
| `the runs did not start` | a stage before the queues failed | The lines printed under it are the end of `logs/day.log`; they name the stage. |
| `FAILED <run>` in a queue log, `CUDA out of memory` in its log | another process took the GPU | `nvidia-smi`; free it; start again when the driver has ended. |
| `FAILED <run>`, a hardware error in its log (`CUDA error`, `Xid`, `ECC`) | that GPU | Start again with `LSAE_GPUS` naming the other GPUs. |
| `FAILED <run>`, its log ends with no error, or with `Killed` | host memory ran out while models were loading | Fewer GPUs at once (`LSAE_GPUS`), or more memory from the scheduler. |
| `FAILED <run>`, `not started: N GB free` in its log | the disk is nearly full | Free disk. Checkpoints remain only for runs whose downstream tasks failed (and for all runs with `LSAE_KEEP_CHECKPOINTS=1`). |
| `FAILED <run>`, `FileExistsError` in its log | two drivers wrote the same run | Stop, make sure one copy is running, start again. Never pass `--force` and never delete the run's folder. |
| `FAILED downstream <run>` in a queue log | read the end of `logs/downstream-<run name>.log` | Start again when the driver has ended: with its checkpoint still there, only the downstream tasks are repeated, not the training. |
| `status` says a run's checkpoint is gone | the checkpoint was deleted before the downstream tasks were scored | Tell the person; training it again is the lead author's decision. |
| The same run fails again in the same way | a real bug | Put its name in `logs/skip.txt`, keep the last 40 lines of each attempt's log for the lead author, and let the rest run. |
| `SAVE FAILED` in `logs/save.log` | a network blip | The next upload, 20 minutes later, sends what this one did not. If it persists: `bash scripts/cluster/start_here.sh save`. |
| The uploads keep failing after the runs have started | Hugging Face unreachable, or the token was withdrawn | Let the runs finish, then `bash scripts/cluster/run_day.sh pack` writes `results.tgz` (every run's files and the logs, no checkpoints). Send that file. |
| The machine rebooted, or the job hit its time limit | | Give the start command again (under a scheduler, submit again). |
| A run's `kl` rises to several nats and stays there for hundreds of updates, or its `active` falls far below `K` | this is a result, and what the gradient clip is there to prevent | Let it finish. Tell the person which run and at which step. Do not restart or change it. |

## Rules

These keep the results usable. If one of them seems to stand in the way, ask first.

1. **Change nothing that defines a run**: the configs, seeds, learning rates, the clip, the number of contexts, the
   downstream data's expected hashes, or anything under `src/`. A run that trains badly is a measurement. It is
   reported as it came out.
2. **Leave the list alone**: `scripts/cluster/plan.py` and `scripts/cluster/done.txt` decide what runs and in what
   order. `logs/skip.txt` is the one way to leave a run out, for one that keeps failing.
3. **Delete nothing under `runs/`.** To run a finished run again, ask first.
4. **One driver at a time** in a checkout. The script refuses a second; do not work around the refusal, and do not
   call `scripts/cluster/run_day.sh` yourself except for `status` and `pack`.
5. **Nothing else on these GPUs** while it runs.
6. **The token stays in `.env`.** Not in a command line, a log, a message or a commit.
7. **Do not commit or push** from the cluster. If the scripts in `scripts/cluster/` or `scripts/remote/` need a
   change to work on this machine (a path, a container flag, a scheduler line), make the smallest one, keep the
   output of `git diff`, and send it with the results.

## When it has finished

`logs/day.log` ends with `all queues finished`, `saved` and a line for `results.tgz`, and `status` shows
`SUMMARY 72 runs: all done`. Run `bash scripts/cluster/start_here.sh save` once more; it prints the repository's
name.

**Nothing has to be sent by hand.** Every upload carries all of it to the lead author's private repository
(`<account of the token>/lsae-cluster`): each run's `config.yaml`, `metrics.jsonl`, `metrics.parquet`, `final.json`
and `behaviour.json`; everything under `logs/`, with the earlier attempts in `logs/history/` and your
`logs/NOTES.md`; the configs; and three files each upload writes first: `logs/git-state.txt` (the commit and any
change to tracked files), `logs/machine.txt` (the GPUs) and `logs/status.txt` (the state of every run).
Checkpoints are not sent: nothing reads them once a run has its downstream scores.

So the only message to the lead author is that it has finished, or how far it got, with anything worth knowing
that is not already in `logs/NOTES.md`. Put what you would say into that file before the last `save`.

If access ends before the list does, the same holds for what has finished. What finished more than 20 minutes
before the end is already uploaded; run `save` once more if you still can.

## For the lead author: getting the results back

```bash
hf download <account>/lsae-cluster --repo-type dataset --local-dir cluster-results    # a folder of its own
```

Download into a folder of its own, not the repository root: the cluster trains again three runs of 9 Dec that the
laptop already holds under the same names (their checkpoints were not kept, so their downstream tasks could not be
scored), and a download onto the root would overwrite them. Move those three aside first if the cluster's are to
replace them, copy `cluster-results/runs/*` into `runs/`, then:

```bash
python scripts/refresh_report.py                                   # the report's generated tables
python scripts/improve_tables.py > plans/archive/2026-11-27-improvement-loop-tables.md
python scripts/paper_tables.py --out Lagrangian-Neural-Mask        # the paper's tables
```

## Where the reasons are

| File | What it explains |
|---|---|
| `scripts/cluster/start_here.sh` | the wrapper: machine check, container, the check, starting the runs |
| `scripts/cluster/run_day.sh` | what runs inside: stages, queues, the downstream tasks, status |
| `scripts/cluster/plan.py` | the list of runs and its order |
| `scripts/cluster/save.py` | the upload |
| `scripts/behaviour.py` | the downstream tasks |
| `src/lsae/experiments/improve.py` | `large_configs()`: every setting of these runs |
| `plans/archive/2026-12-08-large-models.md` | why these runs, what was checked on rented GPUs first, what is still open |
| `plans/archive/2026-11-27-improvement-loop-report.md` | the method, every result so far, the caveats |

What was tested before this was handed over (9 Dec, rented A100 80 GB cards, no container, commit 5a9accf):

- the check end to end through `start_here.sh` for both models, downstream tasks and the rebuilt downstream data
  included (the data came out byte for byte the lead author's); only the upload was refused, for want of a token;
- a real start of the driver on one GPU for four minutes: the list of 72, the queue, `status`, a second start
  refused, `stop`; one Qwen3-14B run took 31 GB of host memory while it loaded;
- the downstream tasks at full size on a real Qwen3-14B checkpoint, in two parts: the per-token passes completed
  (55 minutes); the benchmark passes ran out of GPU memory at 8,192 tokens a batch and then passed at the 2,048 the
  script now uses (6 minutes, peak 41 GiB), with the two circuit tasks (32 seconds). The whole of it in one go has
  not been run on Qwen3-14B. On Qwen3-8B it ran in one go on a real checkpoint (10 minutes, plus 97 seconds once
  for the unmodified model's answers), and its test KL equalled the run's own;
- short runs of every arm on Qwen3-14B at 128 and 256 neurons a layer;
- the driver (queues, restarts, failures, the skip list, GPU selection, status) in `tests/test_cluster_scripts.py`,
  with stand-ins for the programs it calls.

Not tested: the Docker and Apptainer commands, the upload itself (a rented machine is never given the token), the
Slurm template, and eight queues at once with these runs. The first round (5 Dec) ran eight queues of Qwen3-8B runs
through this wrapper's Docker path as it then was.
