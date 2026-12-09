#!/usr/bin/env bash
# Qwen3-8B and Qwen3-14B on a machine with several 80 GB GPUs, in one command, from a clone of this repository on the host:
#
#   git clone -b rewrite/pipeline https://github.com/raymondzmc/Lagrangian-SAE.git lsae && cd lsae
#   echo "HF_TOKEN=<the token you were sent>" > .env
#   bash scripts/cluster/start_here.sh            # checks the machine, builds the container, runs the 40-minute check,
#                                                 # and only if that passes starts the runs in the background
#
#   bash scripts/cluster/start_here.sh status     # one line per run, and the last uploads
#   bash scripts/cluster/start_here.sh save       # upload everything now (it also happens every 20 minutes and at the end)
#   bash scripts/cluster/start_here.sh stop       # stop the runs (finished ones are kept; "start_here.sh" resumes the rest)
#   bash scripts/cluster/start_here.sh check      # the check only
#   bash scripts/cluster/start_here.sh foreground # the same as no argument, but the runs stay in this shell until they
#                                                 # end: for a scheduler's job script (sbatch and the like)
#
# The instruction for the person or agent running this, with what to expect, what to do when something fails and
# what not to change: scripts/cluster/README.md.
#
# What it needs: Docker with the NVIDIA runtime (or Singularity/Apptainer, see below), GPUs of 80 GB or more with
# nothing else on them (a Qwen3-14B run peaks at 66 to 71 GiB, a Qwen3-8B run at 46; with LSAE_FIRST8=1 a Qwen3-8B
# run uses 76 GB), about 300 GB of free disk here (60 GB with LSAE_KEEP_CHECKPOINTS=0), internet access, and .env
# with HF_TOKEN.
#
# What happens (second round, 9 Dec; the list and its order are scripts/cluster/plan.py): on Qwen3-8B and Qwen3-14B
# the method with its cut-off following the batch, the tracked cut-off and top-k with the correction, every arm with
# its gradient clipped and the frozen model in half precision (the first round's Qwen3-8B runs, which were not
# clipped, stay as the record of the first recipe); 64 and 128 neurons a layer on three seeds, then 32 and 256 on
# seed 42; less the runs that have finished elsewhere (scripts/cluster/done.txt). About 45 runs; the hours are in
# plans/2026-12-08-large-models.md. LSAE_FIRST8=1 runs Qwen3-8B as first planned instead (the method only, not
# clipped). The list is dealt to the GPUs in order of priority. Results go to the private Hugging Face dataset
# <account of the token>/lsae-cluster every 20 minutes, so whatever has finished when access ends is safe. Nothing
# has to be copied by hand. Get it back with:
#   hf download <account>/lsae-cluster --repo-type dataset --local-dir .
#
# If something fails: the message names the log to read. The command can always be run again; a finished run is
# never repeated. With Claude Code in this repository, ask it to read this file and the documents below.
#
# Documents (paths from the repository root)
#   scripts/cluster/plan.py                           the runs and their order
#   scripts/cluster/run_day.sh                        what runs inside the container: stages, queues, settings
#   scripts/cluster/save.py                           the upload
#   scripts/cluster/Dockerfile                        the container
#   src/lsae/experiments/improve.py                   large_configs(): the runs' settings (end of the file)
#   plans/2026-12-08-large-models.md                  why these runs, what was checked on rented cards first, the rules
#   plans/2026-11-27-improvement-loop-report.md       what the method is, every result so far, caveats
#   runs/INDEX.md, runs/SCHEMA.md                     one line per earlier run; what each logged quantity means
#   README.md                                         the repository's layout and how a single run is started
#
# What was tested, on rented A100 80 GB cards on 8 and 9 Dec: both models' runs from these configs, start to
# final.json (Qwen3-14B did not fit an 80 GB card before 8 Dec; it does now, see the plan); and at commit 155fd2e
# "run_day.sh check" itself on one such card, inside the same base image: CHECK OK il8 (peak 45.7 GiB), CHECK OK il14
# (69.2 GiB), and the saving step refusing for want of a token, as it should there. Short runs of the arms that had
# not run on Qwen3-14B also passed (top-k at 128 a layer, and all three arms at 256). Not tested: this wrapper's
# docker and Singularity commands with the new list, the upload with the new file patterns, and many queues at once
# (the first round ran eight).
# If the wrapper itself fails, start a container from the image by hand and run it inside (it then runs the stages
# directly), or run scripts/cluster/run_day.sh check and full yourself. If runs fail with "out of memory",
# something else is using the GPUs.
set -uo pipefail
cd "$(dirname "$0")/../.."
mode="${1:-all}"
image="${LSAE_IMAGE:-lsae}"
name="${LSAE_CONTAINER:-lsae-day}"
base="pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime"
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
mkdir -p logs

# ---------------------------------------------------------------- how commands are run in the container
# LSAE_ENGINE chooses: docker, apptainer, singularity, or host (no container: the stages run in this shell and build
# their own Python environment in .venv; needs git, curl, Linux on x86-64 and an NVIDIA driver that runs CUDA 12.6).
case "${LSAE_ENGINE:-}" in
  docker|apptainer|singularity) engine="$LSAE_ENGINE" ;;
  host|inside) engine=inside ;;
  "")
    if [ -f /.dockerenv ] || [ -n "${SINGULARITY_NAME:-}${APPTAINER_NAME:-}" ]; then
      engine=inside        # already in a container: run the stages directly
    elif command -v docker > /dev/null 2>&1; then
      engine=docker
    elif command -v apptainer > /dev/null 2>&1; then
      engine=apptainer
    elif command -v singularity > /dev/null 2>&1; then
      engine=singularity
    else
      echo "no docker, apptainer or singularity here: run this again with LSAE_ENGINE=host (no container), or start a container from $base yourself and run it inside"; exit 1
    fi ;;
  *) echo "LSAE_ENGINE is '$LSAE_ENGINE': use docker, apptainer, singularity or host"; exit 1 ;;
esac

inside() {   # inside <command>...: in the foreground
  case "$engine" in
    docker) docker run --rm --gpus all --ipc=host -v "$PWD":/workspace/lsae -w /workspace/lsae -e LSAE_FIRST8 -e LSAE_DOWNSTREAM "$image" "$@" ;;
    inside) "$@" ;;
    *) "$engine" exec --nv --bind "$PWD":/workspace/lsae --pwd /workspace/lsae lsae.sif "$@" ;;
  esac
}

build() {
  case "$engine" in
    docker)
      docker image inspect "$image" > /dev/null 2>&1 || { say "building the container"; docker build -q -t "$image" scripts/cluster > logs/docker-build.log 2>&1 || { echo "the build failed: logs/docker-build.log"; exit 1; }; } ;;
    inside) : ;;
    *)
      if [ ! -f lsae.sif ]; then
        say "building lsae.sif (untested path)"
        printf 'Bootstrap: docker\nFrom: %s\n%%post\n  apt-get update -qq && apt-get install -y -qq git curl ca-certificates\n' "$base" > logs/lsae.def
        "$engine" build --fakeroot lsae.sif logs/lsae.def > logs/sif-build.log 2>&1 \
          || { echo "building lsae.sif failed (logs/sif-build.log): it needs --fakeroot or root, to install git and curl in the image"; exit 1; }
      fi ;;
  esac
}

case "$mode" in
  all|foreground|check|status|save|stop) ;;
  *) echo "usage: bash scripts/cluster/start_here.sh [status|save|stop|check|foreground]   (no argument: check, then start the runs in the background)"; exit 1 ;;
esac

# ---------------------------------------------------------------- the short commands
if [ "$mode" = status ]; then
  bash scripts/cluster/run_day.sh status
  echo "--- uploads"; tail -3 logs/save.log 2> /dev/null
  echo "--- day"; tail -3 logs/day.log 2> /dev/null
  exit 0
fi
if [ "$mode" = stop ]; then
  if [ "$engine" = docker ]; then
    docker rm -f "$name" > /dev/null 2>&1 && say "stopped"
  else   # the loop that hands out the runs first, or it would start each queue's next run
    for pattern in "scripts/cluster/run_day.sh full" "scripts/remote/queue.sh" "lsae.run" "scripts/cluster/save.py --every"; do pkill -f "$pattern"; done
    say "stopped"
  fi
  exit 0
fi
if [ "$mode" = save ]; then
  build
  inside bash scripts/cluster/run_day.sh save
  exit $?
fi

# ---------------------------------------------------------------- the machine
problems=0
command -v nvidia-smi > /dev/null 2>&1 || { echo "PROBLEM: nvidia-smi is not here"; problems=1; }
if command -v nvidia-smi > /dev/null 2>&1; then
  say "GPUs:"; nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
  small="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '$1 < 79000' | wc -l)"
  busy="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)"
  [ "$small" -gt 0 ] && { echo "PROBLEM: $small GPUs have under 80 GB; a Qwen3-14B run needs 71 GiB"; problems=1; }
  [ "$busy" -gt 0 ] && echo "WARNING: $busy GPUs already hold more than 2 GB; runs on them will run out of memory"
fi
free="$(df -BG --output=avail . | tail -1 | tr -dc '0-9')"
[ "${free:-0}" -lt 300 ] && [ "${LSAE_KEEP_CHECKPOINTS:-1}" != 0 ] && echo "WARNING: ${free:-?} GB free here; the runs write about 480 GB of checkpoints beside 50 GB of models (start with LSAE_KEEP_CHECKPOINTS=0 to delete each run's checkpoint as it finishes; no table reads them)"
grep -Eq '^HF_TOKEN=.+' .env 2> /dev/null || { echo "PROBLEM: no HF_TOKEN in .env at the repository root: results could not be saved off this machine"; problems=1; }
[ "$problems" -eq 0 ] || exit 1

build

# ---------------------------------------------------------------- the check, then the day
if { [ "$mode" = all ] || [ "$mode" = foreground ]; } && [ -f logs/check2-passed ]; then
  say "the check passed before ($(cat logs/check2-passed)); not repeated"
else
  say "check: environment, token file, the two models (16 and 30 GB), the downstream tasks' data, one short run of each model with its downstream tasks, the upload; about 45 minutes; log in logs/check.log"
  inside bash scripts/cluster/run_day.sh check > logs/check.log 2>&1
  grep "CHECK" logs/check.log
  if grep -q "CHECK OK il8" logs/check.log && grep -q "CHECK OK il14" logs/check.log && grep -q "CHECK OK saving" logs/check.log \
     && { [ "${LSAE_DOWNSTREAM:-1}" = 0 ] || { grep -q "CHECK OK downstream il8" logs/check.log && grep -q "CHECK OK downstream il14" logs/check.log; }; }; then
    date -u +%Y-%m-%dT%H:%M:%SZ > logs/check2-passed
  else
    echo "the check did not pass: read logs/check.log (and the log it names). Nothing was started."; exit 1
  fi
fi
[ "$mode" = check ] && exit 0

if [ "$mode" = foreground ]; then
  say "running the day's runs in this shell until they end; progress in logs/day.log and with: bash scripts/cluster/start_here.sh status"
  case "$engine" in
    docker)
      docker rm -f "$name" > /dev/null 2>&1
      docker run --rm --name "$name" --gpus all --ipc=host -v "$PWD":/workspace/lsae -w /workspace/lsae \
        -e CONTEXTS -e LSAE_FIRST8 -e LSAE_SAVE_CHECKPOINTS -e LSAE_KEEP_CHECKPOINTS -e LSAE_SAVE_REPO -e LSAE_DOWNSTREAM "$image" \
        bash -c 'bash scripts/cluster/run_day.sh full > logs/day.log 2>&1' ;;
    inside) bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 ;;
    *) "$engine" exec --nv --bind "$PWD":/workspace/lsae --pwd /workspace/lsae lsae.sif bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 ;;
  esac
  status=$?
  say "the runs ended (exit status $status); last lines of logs/day.log:"; tail -3 logs/day.log
  exit "$status"
fi

say "starting the day's runs in the background"
case "$engine" in
  docker)
    docker rm -f "$name" > /dev/null 2>&1
    docker run -d --name "$name" --gpus all --ipc=host -v "$PWD":/workspace/lsae -w /workspace/lsae \
      -e CONTEXTS -e LSAE_FIRST8 -e LSAE_SAVE_CHECKPOINTS -e LSAE_KEEP_CHECKPOINTS -e LSAE_SAVE_REPO -e LSAE_DOWNSTREAM "$image" \
      bash -c 'bash scripts/cluster/run_day.sh full > logs/day.log 2>&1' > /dev/null || { echo "the container did not start"; exit 1; } ;;
  inside) nohup bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 < /dev/null & ;;
  *) nohup "$engine" exec --nv --bind "$PWD":/workspace/lsae --pwd /workspace/lsae lsae.sif bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 < /dev/null & ;;
esac
say "started. It needs no terminal: you can log out."
echo "  progress:  bash scripts/cluster/start_here.sh status"
echo "  expected:  first results after about 3 hours (Qwen3-8B) and 5 hours (Qwen3-14B) on A100-class GPUs, the whole list after about a day on 8 of them; every 20 minutes what exists is uploaded"
