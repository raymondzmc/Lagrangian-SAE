#!/usr/bin/env bash
# Run on a rented machine, from the repository root: every config given, one after the
# other, skipping any whose run has already finished. One line per event with a UTC time,
# so the wall-clock cost of each run can be read from the output.
#
#   nohup bash scripts/remote/queue.sh configs/timing/*.yaml > logs/queue.log 2>&1 &
set -uo pipefail
# shellcheck source=scripts/remote/threads.sh
source "$(dirname "$0")/threads.sh"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"   # less memory lost to fragmentation
py="${LSAE_PYTHON:-.venv/bin/python}"     # "python" in a cluster job, whose environment is built in the job's own folder
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs
for config in "$@"; do
  name="$(basename "$config" .yaml)"
  if [ -f "runs/$name/final.json" ]; then
    echo "$(stamp) skip $name"
    continue
  fi
  echo "$(stamp) start $name"
  if $py -m lsae.run "$config" > "logs/$name.log" 2>&1; then
    echo "$(stamp) done $name"
  else
    echo "$(stamp) FAILED $name"
  fi
done
echo "$(stamp) queue finished"
