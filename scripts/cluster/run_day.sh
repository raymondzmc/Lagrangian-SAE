#!/usr/bin/env bash
# Qwen3-8B and Qwen3-14B on one machine with several 80 GB GPUs, inside the container of scripts/cluster/Dockerfile,
# from the repository root:
#
#   bash scripts/cluster/run_day.sh check     # about 40 minutes the first time: environment, token file, both models, one short run of each with scoring, the upload
#   nohup bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 &     # the queues, one per GPU
#   bash scripts/cluster/run_day.sh status    # one line per run
#   bash scripts/cluster/run_day.sh save      # send everything to a private Hugging Face dataset repository now
#   bash scripts/cluster/run_day.sh pack      # results.tgz (no checkpoints), to copy a file by hand
#
# The runs and their order are scripts/cluster/plan.py (9 Dec): on both models the method with its cut-off following
# the batch, the tracked cut-off and top-k, every arm in the stable recipe (each update's gradient norm clipped at 10,
# the frozen model in half precision; the configs carry both), at 64 and 128 neurons a layer on three seeds, then 32
# and 256 on seed 42. Runs that finished elsewhere are left out (scripts/cluster/done.txt). The list is dealt to the
# GPUs in turn, so the first lines start first: whatever has finished when access ends is the most important part. A
# finished run is never repeated: the command can be started again after an interruption. With LSAE_FIRST8=1
# Qwen3-8B runs as first planned instead (the method only, not clipped, single precision; 9.2 hours a run, 76 GB).
#
# After a run has its final.json, the downstream tasks are scored on its checkpoint on the same GPU
# (scripts/behaviour.py: agreement with the unmodified model on ARC-Easy, HellaSwag and MMLU, the logit difference
# kept on IOI and MCQA, KL on a second text, per-token KL), into the run's behaviour.json. LSAE_DOWNSTREAM=0 leaves
# that out. The tasks' data is made once by scripts/prepare_behaviour_data.py and must match the lead author's copy
# byte for byte (scripts/cluster/downstream_data.json).
#
# Measured on an A100 80 GB (9 Dec). Qwen3-14B: 2.2 s an update, about 4.4 hours a run from start to its final.json
# (3.0 of updates, 0.85 of the probe, about 0.5 of scoring), 66 to 71 GiB. Qwen3-8B in the stable recipe: 1.2 to 1.6 s
# an update, 2.5 to 3.1 hours a run (0.57 of it the probe, 0.3 scoring), 46 GiB. Nothing else may use these GPUs.
#
# Saving: put HF_TOKEN (write permission) in .env at the repository root. "check" proves the upload works; "full"
# uploads every 20 minutes while it runs and once more at the end, so nothing is lost when access ends. Checkpoints
# (5 GB a Qwen3-8B run, 8.4 GB a Qwen3-14B run; about 240 GB for the whole list) stay on this machine unless
# LSAE_SAVE_CHECKPOINTS=1, and are deleted as each run finishes with LSAE_KEEP_CHECKPOINTS=0 (for a short disk).
#
# Settings (environment variables): CONTEXTS (training contexts a run, 20000), HF_HOME (where the models and the
# dataset are downloaded, about 50 GB; by default .cache/huggingface in the checkout, so that a container's own home,
# which is lost with the container, does not hold them).
set -uo pipefail
cd "$(dirname "$0")/../.."
mode="${1:-check}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export LSAE_MIN_MBPS=0 PATH="$HOME/.local/bin:$PATH"
export LSAE_SAVE_CHECKPOINTS="${LSAE_SAVE_CHECKPOINTS:-0}"
CONTEXTS="${CONTEXTS:-20000}"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs

if [ "$mode" = status ]; then
  # One line per run of the list, then one SUMMARY line. A run is:
  #   done     its final.json and its behaviour.json (the downstream tasks) are there
  #   failed   its queue logged FAILED for it since the last start (the reason is at the end of logs/<run>.log)
  #   running  it has begun and its process is alive, or its log of updates changed in the last 5 minutes
  #   stopped  it has begun, has no process and no recent update: it was interrupted, and starts again from its
  #            first update at the next start. (Seen from inside another container a run's process is not visible,
  #            and a run being scored, which writes nothing for 20 to 40 minutes, then shows as stopped: use
  #            "start_here.sh status" on the host.)
  #   waiting  not begun
  [ -f logs/configs.txt ] || { echo "SUMMARY no list yet: the runs have not been started (logs/configs.txt is missing)"; exit 0; }
  total=0; done_n=0; failed_n=0; running_n=0; stopped_n=0; waiting_n=0
  for d in $(cat logs/configs.txt); do
    n="$(basename "$d" .yaml)"
    total=$((total + 1))
    if [ -f "runs/$n/final.json" ] && { [ -f "runs/$n/behaviour.json" ] || [ "${LSAE_DOWNSTREAM:-1}" = 0 ]; }; then
      echo "done     $n"; done_n=$((done_n + 1))
    elif [ -f "runs/$n/final.json" ] && grep -qsh "FAILED downstream $n\$" logs/queue-gpu*.log; then
      echo "failed   $n  (trained and scored; its downstream tasks failed: logs/downstream-$n.log)"; failed_n=$((failed_n + 1))
    elif [ -f "runs/$n/final.json" ] && [ ! -f "runs/$n/checkpoint.pt" ]; then
      echo "failed   $n  (trained and scored, but its checkpoint is gone, so its downstream tasks cannot be scored: ask the lead author)"; failed_n=$((failed_n + 1))
    elif [ -f "runs/$n/final.json" ]; then
      echo "running  $n  (trained and scored; downstream tasks next or under way)"; running_n=$((running_n + 1))
    elif grep -qsh "FAILED $n\$" logs/queue-gpu*.log; then
      echo "failed   $n  (logs/$n.log)"; failed_n=$((failed_n + 1))
    elif [ -f "runs/$n/metrics.jsonl" ]; then
      if pgrep -f "lsae.run .*/$n.yaml" > /dev/null 2>&1 || [ -n "$(find "runs/$n/metrics.jsonl" -mmin -5 2> /dev/null)" ]; then
        echo "running  $n  $(tail -1 "runs/$n/metrics.jsonl" | cut -c1-120)"; running_n=$((running_n + 1))
      else
        echo "stopped  $n  (no process and no update in the last 5 minutes)"; stopped_n=$((stopped_n + 1))
      fi
    else
      echo "waiting  $n"; waiting_n=$((waiting_n + 1))
    fi
  done
  if [ "$done_n" -eq "$total" ]; then echo "SUMMARY $total runs: all done"
  else echo "SUMMARY $total runs: $done_n done, $running_n running, $failed_n failed, $stopped_n stopped, $waiting_n waiting"; fi
  exit 0
fi
if [ "$mode" = save ]; then
  .venv/bin/python scripts/cluster/save.py
  exit $?
fi
if [ "$mode" = pack ]; then
  tar czf results.tgz --exclude='*.pt' --exclude='snapshots' $(ls -d runs/il8-* runs/il14-* 2> /dev/null) logs
  ls -la results.tgz
  exit 0
fi

echo "$(stamp) environment"
bash scripts/remote/bootstrap.sh || { echo "environment failed"; exit 1; }
gpus="$(nvidia-smi -L | wc -l)"
echo "$(stamp) $gpus GPUs"

if [ "$mode" = check ]; then
  .venv/bin/python scripts/cluster/plan.py --check ${LSAE_FIRST8:+--first8} > logs/configs-check.txt || exit 1
  list=logs/configs-check.txt
else
  .venv/bin/python scripts/cluster/plan.py --contexts "$CONTEXTS" ${LSAE_FIRST8:+--first8} > logs/configs.txt || exit 1
  list=logs/configs.txt
fi
echo "$(stamp) $(wc -l < "$list") runs listed"

echo "$(stamp) token file (about 10 minutes the first time)"
# shellcheck disable=SC2046
bash scripts/remote/tokens_for.sh $(cat "$list") || { echo "token file failed: logs/tokens*.log"; exit 1; }
echo "$(stamp) models (16 GB and 30 GB)"
.venv/bin/python - <<'PY' || { echo "model download failed"; exit 1; }
from huggingface_hub import snapshot_download
for name in ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B"):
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
  local n="$2" model out="behaviour.json"
  [ "${LSAE_DOWNSTREAM:-1}" = 0 ] && return 0
  [ "${3:-}" = --quick ] && out="quick-behaviour.json"
  [ -f "runs/$n/final.json" ] || return 0
  [ -f "runs/$n/$out" ] && return 0
  [ -f "runs/$n/checkpoint.pt" ] || { echo "$(stamp) FAILED downstream $n"; echo "no checkpoint in runs/$n" > "logs/downstream-$n.log"; return 0; }
  case "$n" in il8-*) model=Qwen/Qwen3-8B ;; il14-*) model=Qwen/Qwen3-14B ;; *) return 0 ;; esac
  echo "$(stamp) start downstream $n"
  if ( source scripts/remote/threads.sh; export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
       CUDA_VISIBLE_DEVICES="$1" LSAE_MODEL_DTYPE="" .venv/bin/python scripts/behaviour.py --model "$model" --reuse-scale ${3:-} "runs/$n" ) > "logs/downstream-$n.log" 2>&1 \
     && [ -f "runs/$n/$out" ]; then
    echo "$(stamp) done downstream $n"
  else
    echo "$(stamp) FAILED downstream $n"
  fi
}

one() {   # one <gpu> <config>: a run (the frozen model's precision is in the config), then its downstream tasks
  local n
  n="$(basename "$2" .yaml)"
  CUDA_VISIBLE_DEVICES="$1" LSAE_MODEL_DTYPE="" bash scripts/remote/queue.sh "$2"
  downstream "$1" "$n" ${3:-}
  # a checkpoint is 5 to 8.4 GB and nothing reads it after the downstream tasks: with LSAE_KEEP_CHECKPOINTS=0 it is
  # deleted once the run has both its final.json and its downstream scores
  if [ "${LSAE_KEEP_CHECKPOINTS:-1}" = 0 ] && [ -f "runs/$n/final.json" ] && { [ -f "runs/$n/behaviour.json" ] || [ "${LSAE_DOWNSTREAM:-1}" = 0 ]; }; then
    rm -f "runs/$n/checkpoint.pt"
  fi
}

if [ "$mode" = check ]; then
  : > logs/queue-check.log
  for config in $(cat "$list"); do
    n="$(basename "$config" .yaml)"
    one 0 "$config" --quick | tee -a logs/queue-check.log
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
  done
  LSAE_SAVE_CHECKPOINTS=0 .venv/bin/python scripts/cluster/save.py && echo "CHECK OK saving" || echo "CHECK FAILED saving: results would stay on this machine"
  exit 0
fi

nohup .venv/bin/python scripts/cluster/save.py --every 20 > logs/save.log 2>&1 &
saver=$!

for ((g = 0; g < gpus; g++)); do
  mine="$(awk -v g="$g" -v n="$gpus" '(NR - 1) % n == g' "$list")"
  [ -z "$mine" ] && continue
  ( for config in $mine; do one "$g" "$config"; done ) > "logs/queue-gpu$g.log" 2>&1 &
  echo "$(stamp) GPU $g: $(echo "$mine" | wc -l) runs, first $(basename "$(echo "$mine" | head -1)" .yaml)"
done
for job in $(jobs -p); do [ "$job" = "$saver" ] || wait "$job"; done
echo "$(stamp) all queues finished"
kill "$saver" 2> /dev/null
.venv/bin/python scripts/cluster/save.py
bash scripts/cluster/run_day.sh pack
