# Qwen3-8B and Qwen3-14B on a cluster

If you were asked to run the Qwen3-8B and Qwen3-14B experiments, or anything in this folder: read
`scripts/cluster/README.md` in full before you run or change anything. It is the instruction for this job: what the
machine needs, the one command, what a healthy run looks like, what to do for each failure, and what to send back.

This note is for running the experiments on a cluster. Maintaining this folder for the lead author (adding a
finished run to `done.txt`, changing the plan) is the lead author's own work and is not what the rules below forbid.

The rules that matter most, repeated here so that they are in front of you:

- The job is to run the experiments as they are: 72 training runs, each followed by its downstream tasks. Do not
  change configs, seeds, learning rates, the gradient clip, `scripts/cluster/plan.py`, `scripts/cluster/done.txt`,
  the downstream data's expected hashes, or anything under `src/`. A run that trains badly is a result: let it
  finish and report it.
- Delete nothing under `runs/`. One driver at a time: the script refuses a second, and `scripts/cluster/run_day.sh`
  is not to be called by hand except for `status` and `pack`.
- The Hugging Face token lives in `.env` only. Never print it, pass it on a command line, or commit it.
- Do not commit or push from the cluster. If a script here needs a change to work on this machine, make the
  smallest one and keep the `git diff` for the lead author.
- Start it detached, because the command takes about 45 minutes to return:
  `mkdir -p logs; LSAE_KEEP_CHECKPOINTS=0 nohup bash scripts/cluster/start_here.sh > logs/start.log 2>&1 &`
  (under a scheduler: `... start_here.sh foreground` inside the job). The whole list takes about 40 hours on 8
  A100-class GPUs. Look with `bash scripts/cluster/start_here.sh status` about once an hour, not in a loop of short
  checks; the line `SUMMARY ... all done` is what "finished" means, and `DRIVER not running` with runs left means
  the start command is needed again. The README's section "The procedure, start to finish" is the order of work,
  including what to do when runs fail and what to send back at the end. Keep notes in `logs/NOTES.md`.
