# Qwen3-8B and Qwen3-14B on a cluster

If you were asked to run the Qwen3-8B and Qwen3-14B experiments, or anything in this folder: read
`scripts/cluster/README.md` in full before you run or change anything. It is the instruction for this job: what the
machine needs, the one command, what a healthy run looks like, what to do for each failure, and how to tell that it
has finished. Its section "The procedure, start to finish" is your order of work.

**Since 15 December the job is the last list**: 198 runs on four models, started with `LSAE_PLAN=final` in front
of the same start command, every run's checkpoint uploaded before it is deleted. The README's first section, "15
December: the last list", says what differs; where the text below says 72 runs, read 198 and that section.

The short of it, for orientation only:

1. The person puts the Hugging Face token the lead author sent in `.env` at the repository root, as one line
   `HF_TOKEN=...`. Check it without showing it: `grep -c '^HF_TOKEN=.' .env` prints `1`.
2. One command starts everything: `bash scripts/cluster/start_here.sh` (run it detached, as below). It checks the
   machine, runs a 45-minute check of every stage, and only then starts the 72 runs, one queue a GPU.
3. `bash scripts/cluster/start_here.sh status` shows progress; the same start command continues after any
   interruption. Results upload by themselves every 20 minutes; nothing is sent by hand.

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
  `mkdir -p logs; nohup bash scripts/cluster/start_here.sh > logs/start.log 2>&1 &`
  (under a scheduler: `... start_here.sh foreground` inside the job). The whole list takes 40 to 45 hours on 8
  A100-class GPUs. Look with `bash scripts/cluster/start_here.sh status` about once an hour, not in a loop of short
  checks; the line `SUMMARY ... all done` is what "finished" means, and `DRIVER not running` with runs left means
  the start command is needed again. The README's section "The procedure, start to finish" is the order of work,
  including what to do when runs fail and what to send back at the end. Keep notes in `logs/NOTES.md`.
