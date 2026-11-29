#!/usr/bin/env bash
# Qwen3-8B on one machine with several 80 GB GPUs, inside the container of scripts/cluster/Dockerfile, from the
# repository root:
#
#   bash scripts/cluster/run_day.sh check     # about 30 minutes the first time: environment, token file, model, a short run with scoring, the upload
#   nohup bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 &     # the day's queues, one per GPU
#   bash scripts/cluster/run_day.sh status    # one line per run
#   bash scripts/cluster/run_day.sh save      # send everything to a private Hugging Face dataset repository now
#   bash scripts/cluster/run_day.sh pack      # results.tgz (no checkpoints), to copy a file by hand
#
# Each GPU works through its queue in order of priority: the method, top-k with the correction and the cut-off
# baseline at 64 then 128 neurons a layer on seed 42, then seeds 0 and 1, then 32 and 256 a layer on seed 42. So
# whatever has finished when access ends is the most important part. A finished run is never repeated: the command
# can be started again after an interruption. Measured on an A100 80 GB: 4.4 s an update, about 6.5 hours a run at
# 20,000 contexts, 76 of 80 GB of memory: nothing else may use these GPUs.
#
# Saving: put HF_TOKEN (write permission) in .env at the repository root. "check" proves the upload works; "full"
# uploads every 20 minutes while it runs and once more at the end, so nothing is lost when access ends.
#
# Qwen3-14B does not fit an 80 GB card (out of memory at the first update, 29 Nov) and is left out; LSAE_WITH_14B=1
# adds it on half of the GPUs, for a machine with more memory a card.
#
# Settings (environment variables): CONTEXTS8 (training contexts a run, 20000), SEEDS ("42 0 1"), HF_HOME (where
# the model is downloaded, about 20 GB).
set -uo pipefail
cd "$(dirname "$0")/../.."
mode="${1:-check}"
export LSAE_MIN_MBPS=0 PATH="$HOME/.local/bin:$PATH"
CONTEXTS8="${CONTEXTS8:-20000}"; CONTEXTS14="${CONTEXTS14:-12000}"; SEEDS="${SEEDS:-42 0 1}"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs

if [ "$mode" = status ]; then
  for d in configs/cluster/*.yaml; do
    n="$(basename "$d" .yaml)"
    if [ -f "runs/$n/final.json" ]; then echo "done     $n"
    elif [ -f "runs/$n/metrics.jsonl" ]; then echo "running  $n  $(tail -1 "runs/$n/metrics.jsonl" | cut -c1-120)"
    else echo "waiting  $n"; fi
  done
  grep -h "FAILED" logs/queue-gpu*.log 2> /dev/null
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

out=configs/cluster
flag=""
if [ "$mode" = check ]; then out=configs/cluster-check; CONTEXTS8=120; CONTEXTS14=120; SEEDS=42; flag="--check"; fi
# shellcheck disable=SC2086
.venv/bin/python scripts/derive_cluster.py il8 "$CONTEXTS8" --seeds $SEEDS --out "$out" $flag > logs/configs8.txt || exit 1
if [ "$mode" = full ]; then .venv/bin/python scripts/derive_cluster.py il8 "$CONTEXTS8" --seeds 42 --counts 32 256 --out "$out" >> logs/configs8.txt || exit 1; fi
: > logs/configs14.txt
if [ "${LSAE_WITH_14B:-0}" = 1 ]; then
  # shellcheck disable=SC2086
  .venv/bin/python scripts/derive_cluster.py il14 "$CONTEXTS14" --seeds $SEEDS --out "$out" $flag > logs/configs14.txt || exit 1
fi

echo "$(stamp) token file (about 10 minutes the first time)"
bash scripts/remote/tokens_for.sh "$out"/*.yaml || { echo "token file failed: logs/tokens*.log"; exit 1; }
echo "$(stamp) models"
.venv/bin/python - <<'PY' || { echo "model download failed"; exit 1; }
from huggingface_hub import snapshot_download
import os
for name in ("Qwen/Qwen3-8B",) + (("Qwen/Qwen3-14B",) if os.environ.get("LSAE_WITH_14B") == "1" else ()):
    snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    print("here:", name)
PY

launch() {   # launch <gpu> <dtype or ""> <config>...
  local gpu="$1" dtype="$2"; shift 2
  [ "$#" -eq 0 ] && return
  CUDA_VISIBLE_DEVICES="$gpu" LSAE_MODEL_DTYPE="$dtype" nohup bash scripts/remote/queue.sh "$@" > "logs/queue-gpu$gpu.log" 2>&1 &
  echo "$(stamp) GPU $gpu: $# runs, first $(basename "$1" .yaml)"
}

if [ "$mode" = check ]; then
  n="$(basename "$(head -1 logs/configs8.txt)" .yaml)"
  CUDA_VISIBLE_DEVICES=0 bash scripts/remote/queue.sh "$(head -1 logs/configs8.txt)" | tee logs/queue-check.log
  if [ -f "runs/$n/final.json" ]; then
    .venv/bin/python -c "import json; f = json.load(open('runs/$n/final.json')); print('CHECK OK $n: KL at K', round(f['eval_matched']['kl'], 3), '| train seconds', round(f['train_seconds']))"
  else
    echo "CHECK FAILED $n: tail of logs/$n.log"; tail -5 "logs/$n.log"
  fi
  LSAE_SAVE_CHECKPOINTS=0 .venv/bin/python scripts/cluster/save.py && echo "CHECK OK saving" || echo "CHECK FAILED saving: results would stay on this machine"
  exit 0
fi

nohup .venv/bin/python scripts/cluster/save.py --every 20 > logs/save.log 2>&1 &
saver=$!

first=$gpus
if [ "${LSAE_WITH_14B:-0}" = 1 ]; then first=$((gpus / 2)); fi
for ((g = 0; g < first; g++)); do
  # shellcheck disable=SC2046
  launch "$g" "" $(awk -v g="$g" -v n="$first" '(NR - 1) % n == g' logs/configs8.txt)
done
for ((g = first; g < gpus; g++)); do
  # shellcheck disable=SC2046
  launch "$g" bfloat16 $(awk -v g="$((g - first))" -v n="$((gpus - first))" '(NR - 1) % n == g' logs/configs14.txt)
done
for job in $(jobs -p); do [ "$job" = "$saver" ] || wait "$job"; done
echo "$(stamp) all queues finished"
kill "$saver" 2> /dev/null
.venv/bin/python scripts/cluster/save.py
bash scripts/cluster/run_day.sh pack
