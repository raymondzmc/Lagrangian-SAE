#!/usr/bin/env bash
# Qwen3-8B and Qwen3-14B on one machine with several 80 GB GPUs, inside the container of scripts/cluster/Dockerfile,
# from the repository root:
#
#   bash scripts/cluster/run_day.sh check     # 15 to 25 minutes: environment, token file, models, 50 updates of each model on GPU 0 and 1
#   nohup bash scripts/cluster/run_day.sh full > logs/day.log 2>&1 &     # the day's queues, one per GPU
#   bash scripts/cluster/run_day.sh status    # one line per run
#   bash scripts/cluster/run_day.sh save      # send everything to a private Hugging Face dataset repository now
#   bash scripts/cluster/run_day.sh pack      # results.tgz (no checkpoints), if you prefer to copy a file by hand
#
# Saving: put HF_TOKEN (write permission) in .env at the repository root. "check" proves the upload works; "full"
# uploads every 20 minutes while it runs and once more at the end, so nothing is lost when access ends.
#
# Half of the GPUs take Qwen3-8B and half Qwen3-14B. Each GPU works through its queue in order of priority (the
# method, top-k with the correction and the cut-off baseline at 64 neurons a layer, then at 128, seed 42; then seeds
# 0 and 1), so whatever has finished when access ends is the most important part. A finished run is never repeated:
# the command can be started again after an interruption.
#
# Settings (environment variables): CONTEXTS8 and CONTEXTS14 (training contexts a run; the defaults are sized so that
# seed 42 finishes in about 20 hours), SEEDS ("42 0 1"), HF_HOME (where the models are downloaded, about 50 GB).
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
  tar czf results.tgz --exclude='*.pt' --exclude='*.safetensors' --exclude='snapshots' --exclude='checkpoints' runs/il8-* runs/il14-* logs 2> /dev/null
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
# shellcheck disable=SC2086
.venv/bin/python scripts/derive_cluster.py il14 "$CONTEXTS14" --seeds $SEEDS --out "$out" $flag > logs/configs14.txt || exit 1

echo "$(stamp) token file (about 10 minutes the first time)"
bash scripts/remote/tokens_for.sh "$out"/*.yaml || { echo "token file failed: logs/tokens*.log"; exit 1; }
echo "$(stamp) models"
.venv/bin/python - <<'PY' || { echo "model download failed"; exit 1; }
from huggingface_hub import snapshot_download
for name in ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B"):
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
  launch 0 "" "$(head -1 logs/configs8.txt)"
  if [ "$gpus" -gt 1 ]; then launch 1 bfloat16 "$(head -1 logs/configs14.txt)"; fi
  wait
  [ "$gpus" -gt 1 ] || { CUDA_VISIBLE_DEVICES=0 LSAE_MODEL_DTYPE=bfloat16 bash scripts/remote/queue.sh "$(head -1 logs/configs14.txt)" > logs/queue-gpu0b.log 2>&1; }
  cat logs/queue-gpu*.log
  for f in logs/configs8.txt logs/configs14.txt; do
    n="$(basename "$(head -1 "$f")" .yaml)"
    if [ -f "runs/$n/final.json" ]; then
      .venv/bin/python - "$n" <<'PY'
import json, sys
name = sys.argv[1]
rows = [json.loads(line) for line in open(f"runs/{name}/metrics.jsonl")]
final = json.load(open(f"runs/{name}/final.json"))
times = [r.get("step_seconds") or r.get("seconds") for r in rows if isinstance(r, dict)]
print(f"CHECK OK {name}: {len(rows)} logged steps, KL at K {final['eval_matched']['kl']:.3f}, train seconds {final.get('train_seconds')}")
PY
    else
      echo "CHECK FAILED $n: tail of logs/$n.log"; tail -5 "logs/$n.log"
    fi
  done
  LSAE_SAVE_CHECKPOINTS=0 .venv/bin/python scripts/cluster/save.py && echo "CHECK OK saving" || echo "CHECK FAILED saving: results would stay on this machine"
  exit 0
fi

nohup .venv/bin/python scripts/cluster/save.py --every 20 > logs/save.log 2>&1 &
saver=$!

half=$((gpus / 2)); [ "$half" -lt 1 ] && half=1
for ((g = 0; g < half; g++)); do
  # shellcheck disable=SC2046
  launch "$g" "" $(awk -v g="$g" -v n="$half" '(NR - 1) % n == g' logs/configs8.txt)
done
for ((g = half; g < gpus; g++)); do
  # shellcheck disable=SC2046
  launch "$g" bfloat16 $(awk -v g="$((g - half))" -v n="$((gpus - half))" '(NR - 1) % n == g' logs/configs14.txt)
done
for job in $(jobs -p); do [ "$job" = "$saver" ] || wait "$job"; done
echo "$(stamp) all queues finished"
kill "$saver" 2> /dev/null
.venv/bin/python scripts/cluster/save.py
bash scripts/cluster/run_day.sh pack
