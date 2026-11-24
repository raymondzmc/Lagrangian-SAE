#!/usr/bin/env bash
# A rented machine's job when it runs one command instead of a queue of configs (plan of 2026-11-17: gate 4's pilot,
# gate 2's price read): set-up, the unit tests, the GPU smoke tests, then the command. The log has preflight.sh's
# format, so ``fleet.py status`` and the collector read it the same way.
#
#   mkdir -p logs; nohup bash scripts/remote/script.sh <command file> > logs/preflight.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=scripts/remote/threads.sh
source scripts/remote/threads.sh
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs
python=.venv/bin/python
echo "$(stamp) stage bootstrap"
if ! bash scripts/remote/bootstrap.sh > logs/bootstrap.log 2>&1; then
  echo "$(stamp) FAILED bootstrap: $(tail -1 logs/bootstrap.log)"; exit 1
fi
echo "$(stamp) stage unit-tests"
if ! $python -m pytest -q > logs/unit-tests.log 2>&1; then
  echo "$(stamp) FAILED unit-tests: $(tail -1 logs/unit-tests.log)"; exit 1
fi
tokens=data/tokens/openwebtext-gpt2-s42
echo "$(stamp) stage smoke-tokens"
$python scripts/build_tokens.py --contexts 256 --out "$tokens-smoke.npy" > logs/tokens-smoke.log 2>&1 || echo "$(stamp) FAILED smoke-tokens"
echo "$(stamp) stage cuda-smoke"
if ! HF_HUB_OFFLINE=0 LSAE_SMOKE_DEVICE=cuda $python -m pytest -m gpt2 -q > logs/cuda-smoke.log 2>&1 || grep -q skipped logs/cuda-smoke.log; then
  echo "$(stamp) FAILED cuda-smoke: $(tail -1 logs/cuda-smoke.log)"; exit 1
fi
echo "$(stamp) stage tokens"
# the token files the command, the configs it names and the runs sent with it read (a file already here is kept)
# shellcheck disable=SC2046
if ! bash scripts/remote/tokens_for.sh "$1" $(grep -o 'configs/[^ ]*\.yaml' "$1") runs/*/config.yaml > logs/tokens-for.log 2>&1; then
  echo "$(stamp) FAILED tokens: $(tail -1 logs/tokens-for.log)"; exit 1
fi
echo "$(stamp) stage runs (1)"
echo "$(stamp) start script"
if HF_HUB_OFFLINE=0 bash "$1" > logs/script.log 2>&1; then
  echo "$(stamp) done script"
else
  echo "$(stamp) FAILED script"
fi
echo "$(stamp) preflight finished"
