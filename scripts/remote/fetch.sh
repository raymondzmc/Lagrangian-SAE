#!/usr/bin/env bash
# Run on the laptop, from the repository root: bring back what the runs on a rented
# machine wrote (configs, metrics, final results and logs; checkpoints only if asked).
#
#   scripts/remote/fetch.sh <port> <host> [directory on the machine] [--checkpoints]
set -euo pipefail
port="$1"
host="$2"
dest="${3:-/workspace/lsae}"
exclude="--exclude=checkpoint.pt"
if [ "${4:-}" = "--checkpoints" ]; then exclude=""; fi
staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
# shellcheck disable=SC2086
ssh ${LSAE_SSH_OPTIONS:-} -p "$port" "root@$host" "cd '$dest' && tar -czf - $exclude runs logs" | tar -xzf - -C "$staging"
mkdir -p runs logs/remote
cp -R "$staging/runs/." runs/
cp -R "$staging/logs/." logs/remote/
echo "fetched $(find runs -name final.json | wc -l | tr -d ' ') finished runs in total under runs/"
