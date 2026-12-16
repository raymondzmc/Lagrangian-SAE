#!/usr/bin/env bash
# What scripts/cluster/start_here.sh runs, inside the container or directly, from the repository root. People and
# agents start that script, not this one; the instruction is scripts/cluster/README.md.
#
#   bash scripts/cluster/run_day.sh check     # environment, token file, both models, the downstream data, one short
#                                             # run of each model with scoring and its downstream tasks, the upload
#   bash scripts/cluster/run_day.sh full      # the driver: the queues, one per GPU, until the list is through
#   bash scripts/cluster/run_day.sh status    # one line per run, a SUMMARY line, a DRIVER line (reads files only)
#   bash scripts/cluster/run_day.sh save      # send everything to the private Hugging Face dataset repository now
#   bash scripts/cluster/run_day.sh pack      # results.tgz (no checkpoints), to copy a file by hand
#   Any other argument, or none, prints the usage and starts nothing.
#
# The runs and their order are scripts/cluster/plan.py: on both models the method with its cut-off following the
# batch, the tracked cut-off and top-k, every arm in the stable recipe (each update's gradient norm clipped at 10,
# the frozen model in half precision; the configs carry both), at 32, 64, 128 and 256 neurons a layer on three seeds.
# Runs that finished elsewhere are left out (scripts/cluster/done.txt), and so are runs named in logs/skip.txt. The
# list is dealt to the GPUs in turn, so the first lines start first. A finished run is never repeated.
#
# After a run has its final.json, the downstream tasks are scored on its checkpoint on the same GPU
# (scripts/behaviour.py: agreement with the unmodified model on ARC-Easy, HellaSwag and MMLU, the logit difference
# kept on IOI and MCQA, KL on a second text, per-token KL), into the run's behaviour.json. LSAE_DOWNSTREAM=0 leaves
# that out. The tasks' data is made once by scripts/prepare_behaviour_data.py and must match the lead author's copy
# byte for byte (scripts/cluster/downstream_data.json). The unmodified model's own answers are computed once a model
# and kept in data/behaviour/.
#
# Measured on an A100 80 GB (9 Dec). Qwen3-14B: 2.2 s an update, about 4.4 hours a run from start to its final.json
# (3.0 of updates, 0.85 of the probe, about 0.5 of scoring), 66 to 71 GiB. Qwen3-8B: 1.2 to 1.6 s an update, 2.5 to
# 3.1 hours a run, 46 GiB. Nothing else may use these GPUs.
#
# Settings (environment variables): CONTEXTS (training contexts a run, 20000), LSAE_GPUS (the GPUs to use; else the
# scheduler's CUDA_VISIBLE_DEVICES; else all), LSAE_KEEP_CHECKPOINTS=1 (keep a checkpoint after its run has its
# downstream scores; by default it is deleted then), LSAE_SAVE_CHECKPOINTS=1 (upload checkpoints too), LSAE_STAGGER_SECONDS (120: the queues' starts
# are spread, because every run builds its model in host memory first), LSAE_MIN_FREE_GB (20: a run is not started
# on a fuller disk), HF_HOME (where the models and the datasets are downloaded, about 50 GB; by default
# .cache/huggingface in the checkout, so that a container's own home, which is lost with the container, does not
# hold them).
set -uo pipefail
cd "$(dirname "$0")/../.."
mode="${1:-}"
case "$mode" in
  check|full|status|save|pack) ;;
  *) echo "usage: bash scripts/cluster/run_day.sh check|full|status|save|pack   (people start scripts/cluster/start_here.sh; this is what it runs inside the container). Nothing was started."; exit 1 ;;
esac
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export LSAE_MIN_MBPS=0 PATH="$HOME/.local/bin:$PATH"
# LSAE_PLAN=final (15 Dec): the last list (plan.py --final), on all four models. Every run's trained weights are
# wanted, so each run's checkpoint is uploaded as soon as its downstream tasks are scored and is deleted here only
# after the repository holds it at its full size.
if [ "${LSAE_PLAN:-}" = final ]; then export LSAE_SAVE_CHECKPOINTS="${LSAE_SAVE_CHECKPOINTS:-1}"; fi
export LSAE_SAVE_CHECKPOINTS="${LSAE_SAVE_CHECKPOINTS:-0}"
CONTEXTS="${CONTEXTS:-20000}"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs logs/history
# The driver of the runs ("full") touches logs/day.alive every minute. A fresh one means the runs are being driven,
# from this shell, another container or another node of the same file system: it is how status tells a run that is
# being scored from one that was interrupted, and why a second driver refuses to start.
alive() { [ -n "$(find logs/day.alive -mmin -3 2> /dev/null)" ]; }
skipped() { [ -f logs/skip.txt ] && grep -qxF "$1" logs/skip.txt; }

if [ "$mode" = status ]; then
  # One line per run of the list, a SUMMARY line and a DRIVER line. A run is:
  #   done       its final.json and its behaviour.json (the downstream tasks) are there
  #   set aside  it is named in logs/skip.txt (a run that kept failing; it is not started again)
  #   failed     its queue logged FAILED for it since the last start; the line names the log to read
  #   running    it has begun and the driver is alive (training, being scored, or its downstream tasks)
  #   stopped    it has begun and the driver is not alive: it was interrupted. At the next start its training begins
  #              again from the first update, or only its downstream tasks if it already has its final.json
  #   waiting    not begun
  [ -s logs/configs.txt ] || { echo "SUMMARY no list yet: the runs have not been started (logs/configs.txt is missing or empty)"; exit 0; }
  total=0; done_n=0; failed_n=0; running_n=0; stopped_n=0; waiting_n=0; aside_n=0
  for d in $(cat logs/configs.txt); do
    n="$(basename "$d" .yaml)"
    total=$((total + 1))
    tries=$(( $(ls "logs/history/$n."*.log 2> /dev/null | wc -l) + 1 ))
    if [ -f "runs/$n/final.json" ] && { [ -f "runs/$n/behaviour.json" ] || [ "${LSAE_DOWNSTREAM:-1}" = 0 ]; }; then
      echo "done       $n"; done_n=$((done_n + 1))
    elif skipped "$n"; then
      echo "set aside  $n  (named in logs/skip.txt)"; aside_n=$((aside_n + 1))
    elif grep -qsh "FAILED $n\$" logs/queue-gpu*.log; then
      echo "failed     $n  (attempt $tries; logs/$n.log)"; failed_n=$((failed_n + 1))
    elif [ -f "runs/$n/final.json" ] && grep -qsh "FAILED downstream $n\$" logs/queue-gpu*.log; then
      echo "failed     $n  (trained and scored; its downstream tasks failed: logs/downstream-$n.log)"; failed_n=$((failed_n + 1))
    elif [ -f "runs/$n/final.json" ] && [ ! -f "runs/$n/checkpoint.pt" ]; then
      echo "failed     $n  (trained and scored, but its checkpoint is gone, so its downstream tasks cannot be scored: ask the lead author)"; failed_n=$((failed_n + 1))
    elif [ -f "runs/$n/final.json" ] || [ -f "runs/$n/metrics.jsonl" ]; then
      if [ -f "runs/$n/final.json" ]; then what="trained and scored; downstream tasks next or under way"; else what="$(tail -1 "runs/$n/metrics.jsonl" | cut -c1-120)"; fi
      if alive; then echo "running    $n  $what"; running_n=$((running_n + 1)); else echo "stopped    $n  $what"; stopped_n=$((stopped_n + 1)); fi
    else
      echo "waiting    $n"; waiting_n=$((waiting_n + 1))
    fi
  done
  if [ "$done_n" -eq "$total" ]; then echo "SUMMARY $total runs: all done"
  else echo "SUMMARY $total runs: $done_n done, $running_n running, $failed_n failed, $stopped_n stopped, $waiting_n waiting, $aside_n set aside"; fi
  if alive; then echo "DRIVER alive (the runs are being driven; logs/day.alive is fresh)"
  else echo "DRIVER not running (nothing is driving the runs now; the start command continues with what is not done)"; fi
  exit 0
fi
if [ "$mode" = save ]; then
  git rev-parse HEAD > /dev/null 2>&1 || git config --global --add safe.directory "$PWD" 2> /dev/null || true      # the upload records the commit
  if ! .venv/bin/python -c "import huggingface_hub" > /dev/null 2>&1; then      # a new container: the environment's interpreter lived in the old one
    bash scripts/remote/bootstrap.sh > logs/bootstrap-save.log 2>&1 || { echo "the environment could not be built for the upload: logs/bootstrap-save.log"; exit 1; }
  fi
  .venv/bin/python scripts/cluster/save.py
  exit $?
fi
if [ "$mode" = pack ]; then
  tar czf results.tgz --exclude='*.pt' --exclude='snapshots' $(ls -d runs/il8-* runs/il14-* 2> /dev/null) logs
  ls -la results.tgz
  exit 0
fi

if alive; then
  echo "the runs are already being driven in this checkout (logs/day.alive was touched in the last 3 minutes): nothing started. If that driver is gone, wait 3 minutes or use: bash scripts/cluster/start_here.sh stop"
  exit 1
fi
if [ "$mode" = full ]; then      # from here on, this is the one driver
  touch logs/day.alive
  ( while true; do touch logs/day.alive; sleep 60; done ) > /dev/null 2>&1 &      # no hold on this script's output
  beat=$!
  trap 'kill "$beat" ${saver:-} 2> /dev/null; rm -f logs/day.alive' EXIT
fi
# every run records its commit: inside a container the checkout can belong to another user, and git then refuses it
git rev-parse HEAD > /dev/null 2>&1 || git config --global --add safe.directory "$PWD" 2> /dev/null || true

echo "$(stamp) environment"
bash scripts/remote/bootstrap.sh || { echo "environment failed"; exit 1; }
# The GPUs to use: LSAE_GPUS (indices, spaces or commas), else what the scheduler gave this job
# (CUDA_VISIBLE_DEVICES), else every GPU of the machine.
if [ -n "${LSAE_GPUS:-}" ]; then ids="${LSAE_GPUS//,/ }"
elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then ids="${CUDA_VISIBLE_DEVICES//,/ }"
else ids="$(seq 0 $(( $(nvidia-smi -L | wc -l) - 1 )) | tr '\n' ' ')"; fi
# shellcheck disable=SC2086
set -- $ids
gpus=$#
[ "$gpus" -gt 0 ] || { echo "no GPU to use"; exit 1; }
first_gpu="$1"
echo "$(stamp) $gpus GPUs: $ids"

if [ "$mode" = check ]; then
  .venv/bin/python scripts/cluster/plan.py --check ${LSAE_FIRST8:+--first8} > logs/configs-check.txt || exit 1
  list=logs/configs-check.txt
else
  if [ "${LSAE_PLAN:-}" = final ]; then
    .venv/bin/python scripts/cluster/plan.py --final > logs/configs.txt || exit 1
  else
    .venv/bin/python scripts/cluster/plan.py --contexts "$CONTEXTS" ${LSAE_FIRST8:+--first8} > logs/configs.txt || exit 1
  fi
  list=logs/configs.txt
fi
echo "$(stamp) $(wc -l < "$list") runs listed"

echo "$(stamp) token file (about 10 minutes the first time)"
# shellcheck disable=SC2046
bash scripts/remote/tokens_for.sh $(cat "$list") || { echo "token file failed: logs/tokens*.log"; exit 1; }
echo "$(stamp) models (16 GB and 30 GB; with the last list also the two small ones, 1.5 and 4 GB)"
.venv/bin/python - <<'PY' || { echo "model download failed"; exit 1; }
import os
from huggingface_hub import snapshot_download
for name in ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B") + (("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B") if os.environ.get("LSAE_PLAN") == "final" else ()):
    snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    print("here:", name)
PY

if [ "${LSAE_DOWNSTREAM:-1}" != 0 ]; then
  echo "$(stamp) downstream tasks' data"
  if [ ! -f data/behaviour/manifest.json ]; then
    .venv/bin/python scripts/prepare_behaviour_data.py > logs/downstream-data.log 2>&1 || { echo "downstream data failed: logs/downstream-data.log"; exit 1; }
  fi
  .venv/bin/python - <<'PY' || { echo "downstream data differs from the lead author's copy (a dataset changed upstream?): send logs/downstream-data.log and data/behaviour/manifest.json to the lead author, or start with LSAE_DOWNSTREAM=0 if they agree"; exit 1; }
import hashlib, json
from pathlib import Path
want = json.loads(Path("scripts/cluster/downstream_data.json").read_text())["sha256"]
have = {name: hashlib.sha256((Path("data/behaviour") / name).read_bytes()).hexdigest() for name in want}
bad = sorted(name for name in want if have[name] != want[name])
print("downstream data:", "the same as the lead author's" if not bad else f"DIFFERENT in {', '.join(bad)}")
raise SystemExit(1 if bad else 0)
PY
fi

downstream() {   # downstream <gpu> <run name> [--quick]: the downstream tasks on a finished run's checkpoint
  local gpu="$1" n="$2" quick="${3:-}" model tokens out="behaviour.json"
  [ "${LSAE_DOWNSTREAM:-1}" = 0 ] && return 0
  [ "${3:-}" = --quick ] && out="quick-behaviour.json"
  [ -f "runs/$n/final.json" ] || return 0
  [ -f "runs/$n/$out" ] && return 0
  [ -f "runs/$n/checkpoint.pt" ] || { echo "$(stamp) FAILED downstream $n"; echo "no checkpoint in runs/$n" > "logs/downstream-$n.log"; return 0; }
  # The benchmark passes are batched by padded tokens. At 8192 a batch the masked Qwen3-14B ran out of memory on an
  # 80 GB card (9 Dec, 77.7 GiB allocated), so the large models take smaller batches from the start; the scores do
  # not depend on the batch.
  case "$n" in il8-*) model=Qwen/Qwen3-8B; tokens=4096 ;; il14-*) model=Qwen/Qwen3-14B; tokens=2048 ;;
    il06-*) model=Qwen/Qwen3-0.6B; tokens=8192 ;; il17-*) model=Qwen/Qwen3-1.7B; tokens=8192 ;; *) return 0 ;; esac
  if [ -f "logs/downstream-$n.log" ]; then mv "logs/downstream-$n.log" "logs/history/downstream-$n.$(date -u +%Y%m%dT%H%M%SZ).log"; fi
  echo "$(stamp) start downstream $n"
  score() {   # score [more arguments]: one pass over the downstream tasks
    ( source scripts/remote/threads.sh; export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
      CUDA_VISIBLE_DEVICES="$gpu" LSAE_MODEL_DTYPE="" .venv/bin/python scripts/behaviour.py --model "$model" --reuse-scale --reference-cache data/behaviour --batch-tokens "$tokens" $quick "$@" "runs/$n" ) > "logs/downstream-$n.log" 2>&1
  }
  score
  if [ ! -f "runs/$n/$out" ] && grep -qi "out of memory" "logs/downstream-$n.log"; then      # a card with less room than the one this was sized on
    mv "logs/downstream-$n.log" "logs/history/downstream-$n.$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "$(stamp) downstream $n ran out of GPU memory: once more with smaller batches"
    score --batch-tokens 1024
  fi
  if [ -f "runs/$n/$out" ]; then
    echo "$(stamp) done downstream $n"
  else
    echo "$(stamp) FAILED downstream $n"
  fi
}

one() {   # one <gpu> <config>: a run (the frozen model's precision is in the config), then its downstream tasks
  local n free
  n="$(basename "$2" .yaml)"
  if [ ! -f "runs/$n/final.json" ]; then
    if [ -f "logs/$n.log" ]; then mv "logs/$n.log" "logs/history/$n.$(date -u +%Y%m%dT%H%M%SZ).log"; fi      # an earlier attempt's output
    # a run writes a checkpoint of 5 to 8.4 GB at its end: better not to start than to fail there after hours
    free="$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')"
    if [ "${free:-999}" -lt "${LSAE_MIN_FREE_GB:-20}" ]; then
      echo "$(stamp) FAILED $n"
      echo "not started: ${free} GB free in $PWD, and a run needs ${LSAE_MIN_FREE_GB:-20} (its checkpoint). Free some disk (checkpoints of finished runs whose downstream tasks failed are kept for another try: see status), then start again." > "logs/$n.log"
      return 0
    fi
  fi
  CUDA_VISIBLE_DEVICES="$1" LSAE_MODEL_DTYPE="" bash scripts/remote/queue.sh "$2"
  downstream "$1" "$n" ${3:-}
  # a checkpoint is 5 to 8.4 GB and nothing reads it after the downstream tasks: unless LSAE_KEEP_CHECKPOINTS=1 it is
  # deleted once the run has both its final.json and its downstream scores
  if [ -f "runs/$n/final.json" ] && { [ -f "runs/$n/behaviour.json" ] || [ "${LSAE_DOWNSTREAM:-1}" = 0 ]; }; then
    if [ "${LSAE_PLAN:-}" = final ] && [ "$LSAE_SAVE_CHECKPOINTS" != 0 ] && [ -z "${3:-}" ]; then
      # the last list: the checkpoint goes to the repository first, and stays here if that did not succeed
      if [ -f "runs/$n/checkpoint.pt" ]; then
        if .venv/bin/python scripts/cluster/save.py --run "$n" >> logs/save.log 2>&1; then
          echo "$(stamp) checkpoint saved $n"
          [ "${LSAE_KEEP_CHECKPOINTS:-0}" = 0 ] && rm -f "runs/$n/checkpoint.pt"
        else
          echo "$(stamp) CHECKPOINT NOT SAVED $n (kept in runs/$n; see logs/save.log; 'start_here.sh save' sends it)"
        fi
      fi
    elif [ "${LSAE_KEEP_CHECKPOINTS:-0}" = 0 ]; then
      rm -f "runs/$n/checkpoint.pt"
    fi
  fi
}

if [ "$mode" = check ]; then
  : > logs/queue-check.log
  for config in $(cat "$list"); do
    n="$(basename "$config" .yaml)"
    one "$first_gpu" "$config" --quick | tee -a logs/queue-check.log
    if [ -f "runs/$n/final.json" ]; then
      .venv/bin/python -c "import json; f = json.load(open('runs/$n/final.json')); print('CHECK OK ${n%%-*} $n: KL at K', round(f['eval_matched']['kl'], 3), '| train seconds', round(f['train_seconds']), '| peak memory GiB', round(f.get('peak_memory_gb') or 0, 1))"
    else
      echo "CHECK FAILED ${n%%-*} $n: tail of logs/$n.log"; tail -5 "logs/$n.log"
    fi
    # a check's results must not stand in for the run of the same name: what it wrote is moved aside (and nothing else
    # of the folder, which may hold a tracked hypothesis.md)
    mkdir -p "runs-check/$n"
    if [ "${LSAE_DOWNSTREAM:-1}" != 0 ]; then
      if [ -f "runs/$n/quick-behaviour.json" ]; then
        .venv/bin/python -c "import json; b = json.load(open('runs/$n/quick-behaviour.json')); print('CHECK OK downstream ${n%%-*} $n:', ', '.join(f'{k} agreement {v[\"agreement_with_unmodified\"]:.2f}' for k, v in b['benchmarks'].items()), '| seconds', round(b['seconds']))"
      else
        echo "CHECK FAILED downstream ${n%%-*} $n: tail of logs/downstream-$n.log"; tail -5 "logs/downstream-$n.log"
      fi
    fi
    for f in config.yaml metrics.jsonl metrics.parquet final.json checkpoint.pt quick-behaviour.json; do
      if [ -e "runs/$n/$f" ]; then mv -f "runs/$n/$f" "runs-check/$n/$f"; fi
    done
    rmdir "runs/$n" 2> /dev/null || true
  done
  LSAE_SAVE_CHECKPOINTS=0 .venv/bin/python scripts/cluster/save.py && echo "CHECK OK saving" || echo "CHECK FAILED saving: results would stay on this machine"
  exit 0
fi

for f in logs/queue-gpu*.log; do      # the last start's queue logs, kept: a run's failures are counted across starts
  [ -f "$f" ] && mv "$f" "logs/history/$(basename "$f" .log).$(date -u +%Y%m%dT%H%M%SZ).log"
done
: > logs/to-run.txt
for config in $(cat "$list"); do      # a run named in logs/skip.txt is not started again (one that failed three times, say)
  if skipped "$(basename "$config" .yaml)"; then echo "$(stamp) set aside (logs/skip.txt): $(basename "$config" .yaml)"; else echo "$config" >> logs/to-run.txt; fi
done

nohup .venv/bin/python scripts/cluster/save.py --every 20 >> logs/save.log 2>&1 &
saver=$!

# One queue a GPU, the list dealt in turn. The queues start two minutes apart: every run first builds its model in
# host memory (about 30 GB for Qwen3-14B, twice that for a moment), and eight at once is 240 to 480 GB.
i=0
for g in $ids; do
  mine="$(awk -v g="$i" -v n="$gpus" '(NR - 1) % n == g' logs/to-run.txt)"
  if [ -n "$mine" ]; then
    ( sleep $((i * ${LSAE_STAGGER_SECONDS:-120})); for config in $mine; do one "$g" "$config"; done ) > "logs/queue-gpu$g.log" 2>&1 &
    echo "$(stamp) GPU $g: $(echo "$mine" | wc -l | tr -d ' ') runs, first $(basename "$(echo "$mine" | head -1)" .yaml)"
  fi
  i=$((i + 1))
done
for job in $(jobs -p); do [ "$job" = "$saver" ] || [ "$job" = "$beat" ] || wait "$job"; done
if [ "${LSAE_PLAN:-}" = final ]; then      # the rate check is read by rule, and what it asks for joins the list by itself
  .venv/bin/python scripts/rate_check.py > logs/rate-check.md 2>&1; verdict=$?
  echo "$(stamp) rate check: $( [ $verdict = 0 ] && echo every arm keeps its rate || { [ $verdict = 3 ] && echo AN ARM MOVES || echo incomplete; } ) (logs/rate-check.md)"
  .venv/bin/python scripts/cluster/plan.py --final > logs/configs.txt
fi
echo "$(stamp) all queues finished"
kill "$saver" 2> /dev/null
.venv/bin/python scripts/cluster/save.py >> logs/save.log 2>&1 && echo "$(stamp) saved" || echo "$(stamp) SAVE FAILED at the end: bash scripts/cluster/start_here.sh save"
bash scripts/cluster/run_day.sh pack
