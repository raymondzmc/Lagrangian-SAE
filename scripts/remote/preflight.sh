#!/usr/bin/env bash
# The whole job of a rented machine: set-up, the unit tests, every kind of arm for a few
# steps on the GPU, the token file, then the configs given (the timing configs if none are),
# one after the other. One line per stage with a UTC time; each stage's own output is
# under logs/.
#
#   mkdir -p logs; nohup bash scripts/remote/preflight.sh [config ...] > logs/preflight.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../.."
# shellcheck source=scripts/remote/threads.sh
source scripts/remote/threads.sh
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p logs
python=.venv/bin/python
tokens=data/tokens/openwebtext-gpt2-s42

echo "$(stamp) stage bootstrap"
if ! bash scripts/remote/bootstrap.sh > logs/bootstrap.log 2>&1; then
  echo "$(stamp) FAILED bootstrap: $(tail -1 logs/bootstrap.log)"
  exit 1
fi
echo "$(stamp) $(tail -1 logs/bootstrap.log)"

# The full token file builds in the background while the tests run; the runs wait for it. A
# machine on its second queue already has it, and every run checks the file's hash itself.
tokens_job=""
if [ -f "$tokens.npy" ] && [ -f "$tokens.json" ]; then
  echo "$(stamp) tokens already here sha256 $(grep -o '"sha256": "[0-9a-f]*"' "$tokens.json" | cut -d'"' -f4)"
else
  echo "$(stamp) stage tokens (background)"
  ( $python scripts/build_tokens.py --contexts 303000 --out "$tokens.npy" > logs/tokens.log 2>&1
    echo "$(stamp) tokens exit $? sha256 $(grep -o '"sha256": "[0-9a-f]*"' "$tokens.json" 2> /dev/null | cut -d'"' -f4)" ) &
  tokens_job=$!
fi

# A failed test here means this machine does not behave like the laptop: nothing after it
# would be worth its rent, so the job stops.
echo "$(stamp) stage unit-tests"
if ! $python -m pytest -q > logs/unit-tests.log 2>&1; then
  echo "$(stamp) FAILED unit-tests: $(tail -1 logs/unit-tests.log)"
  exit 1
fi
echo "$(stamp) $(tail -1 logs/unit-tests.log)"

echo "$(stamp) stage smoke-tokens"
$python scripts/build_tokens.py --contexts 256 --out "$tokens-smoke.npy" > logs/tokens-smoke.log 2>&1 || echo "$(stamp) FAILED smoke-tokens"
echo "$(stamp) smoke-tokens sha256 $(grep -o '"sha256": "[0-9a-f]*"' "$tokens-smoke.json" 2> /dev/null | cut -d'"' -f4)"

echo "$(stamp) stage cuda-smoke"
if ! HF_HUB_OFFLINE=0 LSAE_SMOKE_DEVICE=cuda $python -m pytest -m gpt2 -q > logs/cuda-smoke.log 2>&1 \
    || grep -q skipped logs/cuda-smoke.log; then
  echo "$(stamp) FAILED cuda-smoke: $(tail -1 logs/cuda-smoke.log)"   # a skipped arm counts as a failure
  exit 1
fi
echo "$(stamp) $(tail -1 logs/cuda-smoke.log)"

if [ -n "$tokens_job" ]; then wait "$tokens_job"; fi
if [ ! -f "$tokens.npy" ]; then
  echo "$(stamp) FAILED tokens: $(tail -1 logs/tokens.log)"
  exit 1
fi

configs=("$@")
if [ "${#configs[@]}" -eq 0 ]; then configs=(configs/timing/*.yaml); fi

# A model with its own tokenizer reads the same text, tokenised again from the file above.
qwen=data/tokens/openwebtext-qwen2.5-c256-s42
if grep -qs "$(basename "$qwen").npy" "${configs[@]}" && [ ! -f "$qwen.npy" ]; then
  echo "$(stamp) stage qwen-tokens"
  if ! $python scripts/build_tokens.py --from-file "$tokens.npy" --tokenizer qwen2.5 --context-length 256 \
      --contexts 43000 --out "$qwen.npy" > logs/tokens-qwen.log 2>&1; then
    echo "$(stamp) FAILED qwen-tokens: $(tail -1 logs/tokens-qwen.log)"
    exit 1
  fi
  echo "$(stamp) qwen-tokens sha256 $(grep -o '"sha256": "[0-9a-f]*"' "$qwen.json" | cut -d'"' -f4)"
fi
# The same text further down the file, for runs that train on contexts no earlier run has read (improvement loop,
# Amendment 1): 300,000 contexts, of which the first 43,000 are the file above row for row.
qwen300=data/tokens/openwebtext-qwen2.5-c256-s42-300k
if grep -qs "$(basename "$qwen300").npy" "${configs[@]}" && [ ! -f "$qwen300.npy" ]; then
  echo "$(stamp) stage qwen-300k-tokens"
  if ! $python scripts/build_tokens.py --from-file "$tokens.npy" --tokenizer qwen2.5 --context-length 256 \
      --contexts 300000 --out "$qwen300.npy" > logs/tokens-qwen-300k.log 2>&1; then
    echo "$(stamp) FAILED qwen-300k-tokens: $(tail -1 logs/tokens-qwen-300k.log)"
    exit 1
  fi
  echo "$(stamp) qwen-300k-tokens sha256 $(grep -o '"sha256": "[0-9a-f]*"' "$qwen300.json" | head -1 | cut -d'"' -f4)"
fi
echo "$(stamp) stage runs (${#configs[@]})"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > logs/gpu.csv 2> /dev/null &
sampler=$!
bash scripts/remote/queue.sh "${configs[@]}" | tee logs/queue.log
kill "$sampler" 2> /dev/null
echo "$(stamp) preflight finished"
