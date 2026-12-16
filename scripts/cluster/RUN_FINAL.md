# Run the final list (for the agent on the 8-GPU machine)

You are asked to run the last set of experiments for a paper and make sure every trained model ends up on Hugging
Face. This file is your whole brief. `scripts/cluster/README.md` has the details each step points to; read its
first section ("15 December: the last list") and its section "When something goes wrong" before you start.

"The person" below is whoever you work for on this machine.

## What the job is

- **294 training runs** on four models (Qwen3-0.6B, 1.7B, 8B, 14B), one run per GPU at a time, started by one
  command. 288 of them are the paper's main table (4 models x 6 methods x 4 budgets x 3 seeds); 6 are a check of
  Qwen3-8B's learning rate.
- After each run the script scores it, uploads its folder **with its checkpoint** to a private Hugging Face dataset,
  checks the upload, and only then deletes the local checkpoint.
- About 280 GPU-hours on cards that run a Qwen3-8B run in an hour: a day and a half on 8 of them.
- You do not analyse anything, choose anything, or copy anything by hand.

## What you need before starting

1. A machine with GPUs of **80 GB or more**, nothing else running on them, and internet access.
2. About 150 GB of free disk in the checkout's folder and about 64 GB of host memory per GPU.
3. The Hugging Face token from the lead author, in `.env` at the repository root as one line `HF_TOKEN=...`. The
   person puts it there. Check it without showing it: `grep -c '^HF_TOKEN=.' .env` must print `1`. Then
   `chmod 600 .env`. Never print the token, pass it on a command line, or commit it.

If any of these is missing, stop and tell the person which.

## Steps

1. **Get the code.** In the existing checkout, while nothing is running:

   ```bash
   git pull
   git log -1 --format=%h      # tell the person this commit
   ```

   No checkout yet: `git clone -b rewrite/pipeline https://github.com/raymondzmc/Lagrangian-SAE.git lsae && cd lsae`.

2. **Look at the machine** and note what you find: `nvidia-smi`, `df -h .`, `free -g`. If `sbatch` exists and
   `nvidia-smi` shows no GPU you are on a login node: use the README's section "Under a scheduler", with
   `LSAE_PLAN=final` in front of `LSAE_ENGINE=host` in the job script.

3. **Start it, detached.** The command takes up to 45 minutes to return the first time.

   ```bash
   mkdir -p logs
   LSAE_PLAN=final nohup bash scripts/cluster/start_here.sh > logs/start.log 2>&1 &
   ```

   Started correctly when `logs/start.log` ends with `the queues are running`. If it ends with `Nothing was
   started` or `the runs did not start`, read the lines above that and the README.

   **`LSAE_PLAN=final` must be on every start command you give**, including restarts. Without it the script looks
   at an older list that is already finished.

4. **Check the first finished run.** The first runs to finish train nothing and take 35 minutes or less. In
   `logs/queue-gpu*.log` you must see, for one run, these lines in order:

   ```
   done <run>
   done downstream <run>
   checkpoint saved <run>
   ```

   If you see `CHECKPOINT NOT SAVED <run>` instead, read the end of `logs/save.log` and tell the person at once.
   The checkpoint is still in `runs/<run>/`; do not delete it. The usual cause is the token's permission.

5. **Keep notes** in `logs/NOTES.md`: how you started it, each failure and what you did.

6. **Look about once an hour**, not more often:

   ```bash
   bash scripts/cluster/start_here.sh status
   ```

   Read the `SUMMARY` and `DRIVER` lines. Tell the person when the first runs finish and whenever one fails.

7. **When `DRIVER not running` appears and the summary is not `all done`**, give the start command of step 3
   again. It trains only what is not finished. Two cases are normal:
   - A run failed: read the end of its log (the `failed` line names it) and act on the README's "When something
     goes wrong". A run that fails three times goes on its own line in `logs/skip.txt`; tell the person.
   - `logs/day.log` says `rate check: AN ARM MOVES`: the script added 12 runs to the list by itself. Starting
     again runs them. Do not choose or change a learning rate yourself.

8. **Finished** when both hold:
   - `status` shows `SUMMARY <N> runs: all done` (N is 294, or 306 or more if the rate check added runs), or every
     run is `done` or `set aside`;
   - `grep -h "CHECKPOINT NOT SAVED" logs/queue-gpu*.log logs/history/queue-gpu*.log` shows nothing that a later
     `checkpoint saved` line for the same run does not resolve.

   Then run `bash scripts/cluster/start_here.sh save`, which must print `saved to the private dataset repository`.

9. **Report to the person**: the commit, how many runs are done, set aside or failed (with names), the contents of
   `logs/rate-check.md`, any `the private repository is full` line in `logs/save.log`, and anything you changed.

## Rules

- Run the experiments as they are. Do not change configs, seeds, learning rates, the gradient clip, anything under
  `src/`, `scripts/cluster/plan.py`, or `configs/main-table/`. A run that trains badly is a result: let it finish.
- Delete nothing under `runs/`. In particular never delete a `checkpoint.pt` yourself; the script deletes each one
  after its upload is verified.
- A run whose name ends in `-ck` or `-ck2` before the `K` is a deliberate repeat of an earlier run, made so that
  its weights can be stored. Do not skip it because a similar run exists.
- One driver at a time. Do not call `scripts/cluster/run_day.sh` by hand except through `start_here.sh`.
- Do not commit or push from this machine. If a script needs a change to work here, make the smallest one, keep
  the `git diff`, and tell the person.
- If access to the machine is about to end: run `bash scripts/cluster/start_here.sh save`, then report which runs
  are left.

## What a healthy state looks like

| Where | What you should see |
|---|---|
| `logs/start.log` | `the queues are running` |
| `bash scripts/cluster/start_here.sh status` | `DRIVER alive`, runs moving from `waiting` to `running` to `done` |
| `logs/queue-gpu<N>.log` | per run: `start`, `done`, `start downstream`, `done downstream`, `checkpoint saved` |
| `logs/save.log` | a `saved to the private dataset repository` line every 20 minutes and a `checkpoint saved:` line per run |
| `df -h .` | free space roughly steady (checkpoints leave after upload); a steady fall means uploads are failing |

The list's order, so you know what to expect first: Qwen3-14B's 36 new runs, then the two small models (144 short
runs), then Qwen3-8B's new seeds (16), the rate check (6), and last the repeats on Qwen3-8B (56) and Qwen3-14B (36).
