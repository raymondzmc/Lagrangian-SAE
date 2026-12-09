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
- Delete nothing under `runs/`. Do not start a second copy in the same checkout.
- The Hugging Face token lives in `.env` only. Never print it, pass it on a command line, or commit it.
- Do not commit or push from the cluster. If a script here needs a change to work on this machine, make the
  smallest one and keep the `git diff` for the lead author.
- Start with `LSAE_KEEP_CHECKPOINTS=0 bash scripts/cluster/start_here.sh` (under a scheduler:
  `... start_here.sh foreground` inside the job). The runs take about a day. Look with
  `bash scripts/cluster/start_here.sh status` about once an hour, not in a loop of short checks; its last line,
  `SUMMARY ... all done`, is what "finished" means. The README's section "The procedure, start to finish" is the
  order of work, including what to do when runs fail and what to send back at the end.
