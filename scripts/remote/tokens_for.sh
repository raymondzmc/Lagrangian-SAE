#!/usr/bin/env bash
# Run on a rented machine, from the repository root: build the token files that the given files name (configs, a
# command file, the config.yaml of runs sent to the machine) and that are not here yet. preflight.sh does the same
# for a queue; script.sh calls this for a machine that runs one command.
#
#   bash scripts/remote/tokens_for.sh <file> [<file> ...]
#
# The Qwen file is tokenised again from the GPT-2 file, so that one is built first whenever the Qwen file is needed.
set -uo pipefail
python="${LSAE_PYTHON:-.venv/bin/python}"
gpt2=data/tokens/openwebtext-gpt2-s42
qwen=data/tokens/openwebtext-qwen2.5-c256-s42
named="$(cat "$@" 2> /dev/null | grep -o 'data/tokens/[A-Za-z0-9._-]*\.npy' | sort -u)"
qwen300=data/tokens/openwebtext-qwen2.5-c256-s42-300k   # the same text further down the file (improvement loop, Amendment 1)
need_gpt2=0; need_qwen=0; need_qwen300=0
echo "$named" | grep -qx "$gpt2.npy" && [ ! -f "$gpt2.npy" ] && need_gpt2=1
echo "$named" | grep -qx "$qwen.npy" && [ ! -f "$qwen.npy" ] && need_qwen=1
echo "$named" | grep -qx "$qwen300.npy" && [ ! -f "$qwen300.npy" ] && need_qwen300=1
[ "$need_qwen" -eq 1 ] && [ ! -f "$gpt2.npy" ] && need_gpt2=1
[ "$need_qwen300" -eq 1 ] && [ ! -f "$gpt2.npy" ] && need_gpt2=1
mkdir -p logs data/tokens
if [ "$need_gpt2" -eq 1 ]; then
  HF_HUB_OFFLINE=0 "$python" scripts/build_tokens.py --contexts 303000 --out "$gpt2.npy" > logs/tokens.log 2>&1 || { echo "tokens: $(tail -1 logs/tokens.log)"; exit 1; }
fi
if [ "$need_qwen" -eq 1 ]; then
  HF_HUB_OFFLINE=0 "$python" scripts/build_tokens.py --from-file "$gpt2.npy" --tokenizer qwen2.5 --context-length 256 \
    --contexts 43000 --out "$qwen.npy" > logs/tokens-qwen.log 2>&1 || { echo "qwen-tokens: $(tail -1 logs/tokens-qwen.log)"; exit 1; }
fi
if [ "$need_qwen300" -eq 1 ]; then
  HF_HUB_OFFLINE=0 "$python" scripts/build_tokens.py --from-file "$gpt2.npy" --tokenizer qwen2.5 --context-length 256 \
    --contexts 300000 --out "$qwen300.npy" > logs/tokens-qwen-300k.log 2>&1 || { echo "qwen-300k-tokens: $(tail -1 logs/tokens-qwen-300k.log)"; exit 1; }
fi
exit 0
