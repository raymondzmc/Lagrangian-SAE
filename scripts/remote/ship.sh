#!/usr/bin/env bash
# Run on the laptop, from the repository root: copy the current commit to a rented machine.
#
#   scripts/remote/ship.sh <port> <host> [directory on the machine, default /workspace/lsae]
#
# Only what is committed goes: a one-commit clone, so the machine has neither the
# history nor anything untracked (.env, data, runs), and each run it does records a
# commit with no local changes. Refuses to ship while tracked files are modified.
set -euo pipefail
port="$1"
host="$2"
dest="${3:-/workspace/lsae}"

if ! git diff --quiet HEAD --; then
  echo "tracked files have uncommitted changes; commit them first" >&2
  exit 1
fi
staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
git clone --quiet --depth 1 "file://$PWD" "$staging/lsae"
git -C "$staging/lsae" remote remove origin
# shellcheck disable=SC2086
COPYFILE_DISABLE=1 tar -C "$staging/lsae" --no-xattrs -czf - . | ssh ${LSAE_SSH_OPTIONS:-} -p "$port" "root@$host" "mkdir -p '$dest' && tar -C '$dest' -xzf - --no-same-owner"
echo "shipped $(git rev-parse --short HEAD) to $host:$dest"
