#!/usr/bin/env bash
# Run on the laptop by fetch.sh: move run directories from a staging folder into runs/.
#
#   scripts/remote/merge_runs.sh <staging runs folder> <destination runs folder>
#
# An unfinished run is refreshed. A finished run already on the laptop is never replaced
# by a different one of the same name: that would pass old results off as new ones (or
# the reverse). Such a run is left untouched, named on stderr, and the exit status is 1.
set -uo pipefail
staging="$1"
dest="$2"
mkdir -p "$dest"
new=""
count=0
conflicts=0
for dir in "$staging"/*/; do
  [ -d "$dir" ] || continue
  name="$(basename "$dir")"
  # a folder that holds only what is written by hand (a hypothesis shipped with the commit) is not a run of that machine
  if [ -z "$(find "$dir" -mindepth 1 -maxdepth 1 ! -name hypothesis.md ! -name postmortem.md ! -name digest.md ! -name plots -print -quit)" ]; then
    continue
  fi
  if [ -f "$dest/$name/final.json" ]; then
    if [ -f "$dir/final.json" ] && cmp -s "$dir/final.json" "$dest/$name/final.json"; then
      cp -Rn "$dir". "$dest/$name/"   # the same finished run, fetched before: only add what is missing (a checkpoint)
      continue
    fi
    echo "kept $dest/$name: the run of that name on the machine differs from the finished one here; move it aside first" >&2
    conflicts=$((conflicts + 1))
    continue
  fi
  # a folder of results with no training run in it (an evaluation's json files: no final.json, no metrics.jsonl on
  # either side) only gains files: fixed-KL task, 4 Dec, a second evaluation into the same folder deleted the first's
  if [ ! -f "$dir/final.json" ] && [ ! -f "$dir/metrics.jsonl" ] && [ ! -f "$dest/$name/metrics.jsonl" ]; then
    mkdir -p "$dest/$name"
    cp -R "$dir". "$dest/$name/"
    continue
  fi
  # what is written by hand on the laptop (the improvement loop's hypothesis, digest, postmortem and plots)
  # stays; everything else in an unfinished run is replaced by the machine's
  mkdir -p "$dest/$name"
  find "${dest:?}/$name" -mindepth 1 -maxdepth 1 ! -name hypothesis.md ! -name postmortem.md ! -name digest.md ! -name plots -exec rm -rf {} +
  find "$dir" -mindepth 1 -maxdepth 1 ! -name hypothesis.md ! -name postmortem.md ! -name digest.md ! -name plots -exec cp -R {} "$dest/$name/" \;
  if [ -f "$dest/$name/final.json" ]; then
    new="$new $name"
    count=$((count + 1))
  fi
done
echo "new finished runs: $count (${new# })"
[ "$conflicts" -eq 0 ]
