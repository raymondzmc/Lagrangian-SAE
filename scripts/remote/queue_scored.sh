#!/usr/bin/env bash
# Run on a rented machine, from the repository root (published baselines, 13 Dec): every config given, one after
# the other, each followed by its benchmark scoring (scripts/behaviour.py), which needs the run's checkpoint while
# it is still on the machine. A run that trained the model's own weights holds a copy of the model (3 GB): its
# checkpoint is deleted once it is scored. Runs and scorings already finished are skipped. One line per event with
# a UTC time, in queue.sh's format.
#
#   bash scripts/remote/queue_scored.sh [--quick] configs/published-baselines/<a>.yaml ...
#
# --quick: the full-size check; the benchmarks are scored on a few rows of everything (quick-behaviour.json).
set -uo pipefail
# shellcheck source=scripts/remote/threads.sh
source "$(dirname "$0")/threads.sh"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs
quick=""; scored="behaviour.json"
if [ "${1:-}" = "--quick" ]; then quick="--quick"; scored="quick-behaviour.json"; shift; fi
for config in "$@"; do
  name="$(basename "$config" .yaml)"
  model="$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['model']['name'])" "$config")"
  if [ -f "runs/$name/final.json" ]; then
    echo "$(stamp) skip $name"
  else
    echo "$(stamp) start $name"
    if .venv/bin/python -m lsae.run "$config" > "logs/$name.log" 2>&1; then
      echo "$(stamp) done $name"
    else
      echo "$(stamp) FAILED $name"
      continue
    fi
  fi
  if [ ! -f "runs/$name/$scored" ]; then
    echo "$(stamp) start $name behaviour"
    # shellcheck disable=SC2086
    if .venv/bin/python scripts/behaviour.py --model "$model" --reuse-scale --reference-cache data/behaviour $quick "runs/$name" \
        > "logs/$name.behaviour.log" 2>&1; then
      echo "$(stamp) done $name behaviour"
    else
      echo "$(stamp) FAILED $name behaviour"
    fi
  fi
  if [ -f "runs/$name/$scored" ] && grep -q "^  train: weights" "$config"; then
    rm -f "runs/$name/checkpoint.pt"
    echo "$(stamp) checkpoint of $name deleted (the model's own weights, scored)"
  fi
done
echo "$(stamp) queue finished"
