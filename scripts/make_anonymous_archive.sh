#!/usr/bin/env bash
# The anonymised code archive for submission (plan of 2026-11-17, submission checklist):
#
#   bash scripts/make_anonymous_archive.sh <out.zip> <word to check> [<word to check> ...]
#
# Takes the committed code that produces every number in the paper (src, tests, the scripts that run and score
# experiments, the configs, the pinned environment) from HEAD with `git archive`, leaves out the operational parts that
# identify who ran it and where (the rented-machine scripts and their ledger, STATUS, reports, plans, the paper,
# .claude), and refuses to finish if any word given (names, e-mail addresses, institution, repository name) appears in
# what it would ship. The words are given on the command line so that none of them is written into this repository.
set -euo pipefail
out="$1"; shift
[ "$#" -gt 0 ] || { echo "give at least one identifying word to check for" >&2; exit 2; }
cd "$(dirname "$0")/.."
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git archive HEAD src tests configs scripts pyproject.toml requirements.lock | tar -x -C "$work"
rm -rf "$work/scripts/remote" "$work/scripts/fleet.py" "$work/scripts/collect.py" "$work/scripts/load_env.sh"
sed -i.bak '/^ops = /d' "$work/pyproject.toml" && rm -f "$work/pyproject.toml.bak"   # the rented-machine client
rm -f "$work/src/lsae/ops/fleet.py" "$work/src/lsae/ops/collect.py" "$work/tests/test_collect.py" "$work"/tests/test_fleet*.py "$work/tests/test_remote_scripts.py"
found=0
for word in "$@"; do
  if grep -rIl -i -- "$word" "$work" > "$work/.hits" 2>/dev/null; then
    echo "\"$word\" appears in: $(tr '\n' ' ' < "$work/.hits")" >&2
    found=1
  fi
done
rm -f "$work/.hits"
[ "$found" -eq 0 ] || { echo "not written: remove these first" >&2; exit 1; }
(cd "$work" && zip -qr - .) > "$out"
echo "wrote $out ($(du -h "$out" | cut -f1)); checked for $# words"
