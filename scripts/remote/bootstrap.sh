#!/usr/bin/env bash
# Run on a rented machine, from the repository root: the environment of the README's
# set-up section, built from the lock file, then a check that the GPU is usable.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.local/bin:$PATH"

missing=""
for tool in git curl; do command -v "$tool" > /dev/null || missing="$missing $tool"; done
if [ -n "$missing" ]; then
  apt-get update -qq
  # shellcheck disable=SC2086
  apt-get install -y -qq $missing ca-certificates > /dev/null   # git: every run records its commit
fi
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv --quiet --allow-existing --python 3.12 .venv
uv pip install --quiet --python .venv/bin/python -r requirements.lock
uv pip install --quiet --python .venv/bin/python --no-deps -e .
mkdir -p logs

.venv/bin/python - <<'PY'
import sys

import torch

assert torch.cuda.is_available(), "no CUDA device is visible to PyTorch"
free, total = torch.cuda.mem_get_info()
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | cuda {torch.version.cuda} | "
      f"{torch.cuda.get_device_name(0)} | {total / 2**30:.1f} GiB, {free / 2**30:.1f} free")
PY
