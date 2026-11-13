#!/usr/bin/env bash
# The job of a machine rented for the small-scale screen: set-up, the unit tests, then the
# configs given, several at a time. The screen's runs are small (a 4,096-latent dictionary on a
# 70M-parameter model), so one GPU holds several of them, and the token file they read is
# uploaded from the laptop before this starts instead of being built here: preflight.sh's
# token stages alone would take longer than these runs. Every run still checks the file's hash.
# The log has preflight.sh's line format, so `fleet.py status` reads it.
#
#   mkdir -p logs; nohup bash scripts/remote/screen.sh <runs at a time> <config ...> > logs/preflight.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=scripts/remote/threads.sh
source scripts/remote/threads.sh
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs
python=.venv/bin/python
parallel="$1"
shift

echo "$(stamp) stage bootstrap"
if ! bash scripts/remote/bootstrap.sh > logs/bootstrap.log 2>&1; then
  echo "$(stamp) FAILED bootstrap: $(tail -1 logs/bootstrap.log)"
  exit 1
fi
echo "$(stamp) $(tail -1 logs/bootstrap.log)"

echo "$(stamp) stage unit-tests"
if ! $python -m pytest -q > logs/unit-tests.log 2>&1; then
  echo "$(stamp) FAILED unit-tests: $(tail -1 logs/unit-tests.log)"
  exit 1
fi
echo "$(stamp) $(tail -1 logs/unit-tests.log)"

# One download of each model before the queues start, so that they do not all fetch it at once.
echo "$(stamp) stage models"
if ! $python - "$@" > logs/models.log 2>&1 <<'PY'
import sys

from lsae.config import load_config
from lsae.run import load_model

for name in sorted({load_config(path).model.name for path in sys.argv[1:]}):
    load_model(name, "cuda")
    print("loaded", name)
PY
then
  echo "$(stamp) FAILED models: $(tail -1 logs/models.log)"
  exit 1
fi
echo "$(stamp) $(tail -1 logs/models.log)"

echo "$(stamp) stage runs ($# in $parallel queues)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > logs/gpu.csv 2> /dev/null &
sampler=$!
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # each queue's own share; threads.sh's default is for one job at a time
queues=()
for ((q = 0; q < parallel; q++)); do
  list=()
  i=0
  for config in "$@"; do
    if [ $((i % parallel)) -eq "$q" ]; then list+=("$config"); fi
    i=$((i + 1))
  done
  if [ "${#list[@]}" -gt 0 ]; then
    bash scripts/remote/queue.sh "${list[@]}" &
    queues+=("$!")
  fi
done
wait "${queues[@]}"
kill "$sampler" 2> /dev/null
echo "$(stamp) preflight finished"
