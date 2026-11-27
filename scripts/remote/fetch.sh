#!/usr/bin/env bash
# Run on the laptop, from the repository root: bring back what the runs on a rented
# machine wrote (configs, metrics, final results and logs; checkpoints only if asked).
#
#   scripts/remote/fetch.sh <port> <host> [directory on the machine] [--checkpoints]
#
# Runs go to runs/, through merge_runs.sh, which never replaces a finished run here with
# a different one of the same name. The machine's logs go to logs/remote/<host>-<port>/,
# one folder per machine, so one machine's queue log is never mistaken for another's.
set -euo pipefail
port="$1"
host="$2"
dest="${3:-/workspace/lsae}"
exclude="--exclude=checkpoint.pt --exclude=snapshots"   # snapshots (a checkpoint each) stay on the machine unless asked for
if [ "${4:-}" = "--checkpoints" ]; then
  # a checkpoint is about 150 MB: leave out the ones that are already here
  exclude="--exclude=snapshots"
  for kept in runs/*/checkpoint.pt; do
    [ -f "$kept" ] && exclude="$exclude --exclude=$kept"
  done
fi
staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
# shellcheck disable=SC2086
ssh ${LSAE_SSH_OPTIONS:-} -p "$port" "root@$host" "cd '$dest' && mkdir -p runs logs && tar -czf - $exclude runs logs" | tar -xzf - -C "$staging"
mkdir -p "logs/remote/$host-$port"
cp -R "$staging/logs/." "logs/remote/$host-$port/"
echo "logs are in logs/remote/$host-$port/"
bash "$(dirname "$0")/merge_runs.sh" "$staging/runs" runs
