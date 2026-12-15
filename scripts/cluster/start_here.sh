#!/usr/bin/env bash
# Qwen3-8B and Qwen3-14B on a machine with several 80 GB GPUs, in one command, from a clone of this repository:
#
#   git clone -b rewrite/pipeline https://github.com/raymondzmc/Lagrangian-SAE.git lsae && cd lsae
#   # put the token you were sent in .env as one line, HF_TOKEN=..., and: chmod 600 .env
#   mkdir -p logs
#   nohup bash scripts/cluster/start_here.sh > logs/start.log 2>&1 &      # or plainly: bash scripts/cluster/start_here.sh
#       checks the machine, builds the container, runs the 45-minute check, and only if that passes starts the
#       runs in the background and waits until their queues have begun
#
#   bash scripts/cluster/start_here.sh status     # one line per run, a SUMMARY line, a DRIVER line, the last uploads
#   bash scripts/cluster/start_here.sh save       # upload everything now (it also happens every 20 minutes and at the end)
#   bash scripts/cluster/start_here.sh stop       # stop the runs on this machine (finished ones are kept)
#   bash scripts/cluster/start_here.sh check      # the check only
#   bash scripts/cluster/start_here.sh foreground # as no argument, but the runs stay in this shell until they end:
#                                                 # for a scheduler's job script (sbatch and the like)
#
# THE INSTRUCTION is scripts/cluster/README.md: what the machine needs, how to start under a scheduler or without a
# container, what the runs are and how long they take, what a healthy run looks like, what to do for each failure,
# what must not be changed, and what to send back. This header does not repeat it.
#
# In short: 72 training runs (three arms, four budgets, three seeds, two models; scripts/cluster/plan.py), each
# followed by its downstream tasks, one queue a GPU; results go to the private Hugging Face dataset
# <account of the token>/lsae-cluster every 20 minutes. The command can be given again after any interruption: a
# finished run is never repeated, and a second copy is refused while the first is alive.
#
# Settings (environment variables): LSAE_KEEP_CHECKPOINTS=1 (keep each run's checkpoint; by default it is deleted
# once the run's downstream tasks are scored, since nothing reads it after), LSAE_GPUS="0 1 2" (use only these GPUs), LSAE_ENGINE (docker, apptainer, singularity or host; remembered
# in logs/engine), LSAE_DOWNSTREAM=0 (leave the downstream tasks out; the lead author's decision), LSAE_FIRST8=1
# (Qwen3-8B as first planned: the method only, not clipped), LSAE_IMAGE and LSAE_CONTAINER (Docker names).
set -uo pipefail
cd "$(dirname "$0")/../.."
mode="${1:-all}"
image="${LSAE_IMAGE:-lsae}"
name="${LSAE_CONTAINER:-lsae-day}"
base="pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime"
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
mkdir -p logs

case "$mode" in
  all|foreground|check|status|save|stop) ;;
  *) echo "usage: bash scripts/cluster/start_here.sh [status|save|stop|check|foreground]   (no argument: check, then start the runs in the background)"; exit 1 ;;
esac

# ---------------------------------------------------------------- how commands are run in the container
# LSAE_ENGINE chooses: docker, apptainer, singularity, or host (no container: the stages run in this shell and build
# their own Python environment in .venv; needs git, curl, Linux on x86-64 and an NVIDIA driver that runs CUDA 12.6).
# The choice of the first start is kept in logs/engine, so that status, save and stop need not be told it again.
if [ -z "${LSAE_ENGINE:-}" ] && [ -s logs/engine ]; then LSAE_ENGINE="$(cat logs/engine)"; fi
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
# what a container is given of this shell's settings
envs=(-e CONTEXTS -e LSAE_PLAN -e LSAE_FIRST8 -e LSAE_SAVE_CHECKPOINTS -e LSAE_KEEP_CHECKPOINTS -e LSAE_SAVE_REPO -e LSAE_DOWNSTREAM -e LSAE_GPUS -e LSAE_STAGGER_SECONDS -e LSAE_MIN_FREE_GB)

inside() {   # inside <label> <command>...: in the foreground; the label names the container, so that stop finds it
  local label="$1"
  shift
  case "$engine" in
    docker)
      docker rm -f "$name-$label" > /dev/null 2>&1
      docker run --rm --name "$name-$label" --gpus all --ipc=host -v "$PWD":/workspace/lsae -w /workspace/lsae "${envs[@]}" "$image" "$@" ;;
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
          || { echo "building lsae.sif failed (logs/sif-build.log): it needs --fakeroot or root, to install git and curl in the image. Without that right, use LSAE_ENGINE=host"; exit 1; }
      fi ;;
  esac
}

# The driver of the runs touches logs/day.alive every minute (scripts/cluster/run_day.sh): fresh means the runs are
# being driven, from this machine, a container or another node of the same file system.
driven() {
  [ -n "$(find logs/day.alive -mmin -3 2> /dev/null)" ] && return 0
  [ "$engine" = docker ] && [ -n "$(docker ps -q -f "name=^${name}$" 2> /dev/null)" ]
}

# ---------------------------------------------------------------- the short commands
if [ "$mode" = status ]; then
  bash scripts/cluster/run_day.sh status
  echo "--- uploads"; tail -3 logs/save.log 2> /dev/null
  echo "--- day"; tail -3 logs/day.log 2> /dev/null
  exit 0
fi
if [ "$mode" = stop ]; then
  found=0
  if [ "$engine" = docker ]; then
    for c in "$name" "$name-check" "$name-save"; do docker rm -f "$c" > /dev/null 2>&1 && found=1; done
  else   # the driver first, or it would start each queue's next run; the patterns are this job's own command lines
    for pattern in "scripts/cluster/run_day.sh (full|check)" "scripts/remote/queue.sh configs/cluster2" "lsae.run configs/cluster2" \
                   "scripts/cluster/save.py --every" "scripts/behaviour.py --model Qwen/Qwen3-"; do
      pkill -f "$pattern" && found=1
    done
  fi
  rm -f logs/day.alive
  if [ "$found" = 1 ]; then say "stopped (finished runs are kept; the start command continues with the rest)"
  else say "nothing of this job was running on this machine. Under a scheduler the runs are in a job on another node: cancel that job (scancel <job id>)."; fi
  exit 0
fi
if [ "$mode" = save ]; then
  build
  inside save bash scripts/cluster/run_day.sh save
  exit $?
fi

# ---------------------------------------------------------------- one copy at a time
if driven; then
  echo "the runs are already going in this checkout (logs/day.alive was touched in the last 3 minutes, or the container $name is up)."
  echo "  look:  bash scripts/cluster/start_here.sh status"
  echo "  end:   bash scripts/cluster/start_here.sh stop    (under a scheduler: cancel the job)"
  echo "Nothing was started."
  exit 1
fi
if [ "$engine" = inside ]; then echo host > logs/engine; else echo "$engine" > logs/engine; fi

# ---------------------------------------------------------------- the machine
problems=0
sel=()
[ -n "${LSAE_GPUS:-}" ] && sel=(-i "$(echo "$LSAE_GPUS" | tr -s ' ' ',')")
command -v nvidia-smi > /dev/null 2>&1 || { echo "PROBLEM: nvidia-smi is not here (on a scheduler's login node, start this from a job: see scripts/cluster/README.md)"; problems=1; }
if command -v nvidia-smi > /dev/null 2>&1; then
  say "GPUs:"; nvidia-smi ${sel[@]+"${sel[@]}"} --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
  count="$(nvidia-smi ${sel[@]+"${sel[@]}"} --query-gpu=memory.total --format=csv,noheader,nounits | wc -l | tr -d ' ')"
  small="$(nvidia-smi ${sel[@]+"${sel[@]}"} --query-gpu=memory.total --format=csv,noheader,nounits | awk '$1 < 79000' | wc -l | tr -d ' ')"
  busy="$(nvidia-smi ${sel[@]+"${sel[@]}"} --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l | tr -d ' ')"
  [ "$count" -gt 0 ] || { echo "PROBLEM: no GPU is visible"; problems=1; }
  [ "$small" -gt 0 ] && { echo "PROBLEM: $small GPUs have under 80 GB; a Qwen3-14B run needs 71 GiB (LSAE_GPUS=\"0 1 ...\" names the GPUs to use, if only some are large enough)"; problems=1; }
  [ "$busy" -gt 0 ] && echo "WARNING: $busy GPUs already hold more than 2 GB; runs on them will run out of memory"
  memory="$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo 2> /dev/null)"
  if [ -n "$memory" ] && [ "$memory" -lt $((count * 48)) ]; then
    echo "WARNING: $memory GB of host memory for $count GPUs. A run needs up to 60 GB for a minute while it builds its model (4 GB after), and the queues start two minutes apart for that reason. If runs die with no error in their log, use fewer GPUs (LSAE_GPUS) or more memory."
  fi
fi
free="$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')"
need=130
[ "${LSAE_KEEP_CHECKPOINTS:-0}" = 1 ] && need=540
[ "${free:-0}" -lt "$need" ] && echo "WARNING: ${free:-?} GB free here; the whole list needs about $need GB (130 as it is, with each run's checkpoint deleted once its downstream tasks are scored; 540 with LSAE_KEEP_CHECKPOINTS=1). A run is not started with under 20 GB free."
grep -Eq '^HF_TOKEN=.+' .env 2> /dev/null || { echo "PROBLEM: no HF_TOKEN in .env at the repository root: results could not be saved off this machine"; problems=1; }
[ "$problems" -eq 0 ] || exit 1

build

# ---------------------------------------------------------------- the check, then the day
if { [ "$mode" = all ] || [ "$mode" = foreground ]; } && [ -f logs/check2-passed ]; then
  say "the check passed before ($(cat logs/check2-passed)); not repeated"
else
  say "check: environment, token file, the two models (16 and 30 GB), the downstream tasks' data, one short run of each model with its downstream tasks, the upload; about 45 minutes; log in logs/check.log"
  inside check bash scripts/cluster/run_day.sh check > logs/check.log 2>&1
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
  say "running the runs in this shell until they end; progress in logs/day.log and with: bash scripts/cluster/start_here.sh status"
  case "$engine" in
    docker)
      docker rm "$name" > /dev/null 2>&1      # a stopped one of an earlier start
      docker run --rm --name "$name" --gpus all --ipc=host -v "$PWD":/workspace/lsae -w /workspace/lsae "${envs[@]}" "$image" \
        bash -c 'bash scripts/cluster/run_day.sh full > logs/day.log 2>&1' ;;
    inside) bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 ;;
    *) "$engine" exec --nv --bind "$PWD":/workspace/lsae --pwd /workspace/lsae lsae.sif bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 ;;
  esac
  status=$?
  say "the runs ended (exit status $status); last lines of logs/day.log:"; tail -3 logs/day.log
  exit "$status"
fi

say "starting the runs in the background"
day=""
case "$engine" in
  docker)
    docker rm "$name" > /dev/null 2>&1      # a stopped one of an earlier start
    docker run -d --name "$name" --gpus all --ipc=host -v "$PWD":/workspace/lsae -w /workspace/lsae "${envs[@]}" "$image" \
      bash -c 'bash scripts/cluster/run_day.sh full > logs/day.log 2>&1' > /dev/null || { echo "the container did not start"; exit 1; } ;;
  inside) nohup bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 < /dev/null & day=$! ;;
  *) nohup "$engine" exec --nv --bind "$PWD":/workspace/lsae --pwd /workspace/lsae lsae.sif bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 < /dev/null & day=$! ;;
esac
going() { if [ "$engine" = docker ]; then [ -n "$(docker ps -q -f "name=^${name}$" 2> /dev/null)" ]; else kill -0 "$day" 2> /dev/null; fi; }
say "waiting for the queues to begin (the environment, the list, the models and the data are looked at first: a few minutes)"
began=""
for _ in $(seq 1 240); do      # up to 20 minutes
  if grep -q "GPU .*: .* runs, first" logs/day.log 2> /dev/null; then began=1; break; fi
  going || break
  sleep 5
done
if [ -n "$began" ]; then
  grep "GPU .*: .* runs, first" logs/day.log
  say "the queues are running. It needs no terminal: you can log out."
elif going; then
  say "still preparing after 20 minutes (logs/day.log); it needs no terminal. Look again with status."
else
  echo "the runs did not start; the last lines of logs/day.log:"; tail -5 logs/day.log
  exit 1
fi
echo "  progress:  bash scripts/cluster/start_here.sh status"
echo "  expected:  a Qwen3-8B run takes about 3.5 hours and a Qwen3-14B run about 6 on A100-class GPUs, downstream tasks included; the whole list 40 to 45 hours on 8 of them; every 20 minutes what exists is uploaded"
