#!/usr/bin/env bash
# Run on the laptop, from the repository root, after `source scripts/load_env.sh`: look at the
# fleet every few minutes, bring back the runs of machines that have finished, and destroy
# those machines once every run of theirs is verified here (`fleet.py destroy --finished`
# refuses otherwise). It stops, so that someone looks, when
#
#   - a machine it watched was destroyed (new results are on the laptop),
#   - a stage or a run failed somewhere,
#   - a machine could not be reached twice in a row,
#   - or no machine is left.
#
#   bash scripts/remote/watch.sh [seconds between looks, default 600] >> logs/fleet-watch.log 2>&1
set -uo pipefail
pause="${1:-600}"
fleet() { .venv/bin/python scripts/fleet.py "$@" 2>&1; }
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
unreachable=""
known_failures="${LSAE_KNOWN_FAILURES:-}"   # machine ids whose failure has been seen and is being handled
while true; do
  status="$(fleet status)"
  echo "$(stamp) look"
  echo "$status" | cut -c1-200
  if [ -z "$status" ]; then
    echo "$(stamp) no machine is left"
    exit 0
  fi
  finished="$(echo "$status" | grep ' FINISHED ' | awk '{print $1}' | tr '\n' ' ')"
  if [ -n "$finished" ]; then
    # shellcheck disable=SC2086
    fleet fetch $finished | cut -c1-300
    gone="$(fleet destroy --finished | cut -c1-300)"
    echo "$gone"
    if echo "$gone" | grep -q 'destroyed'; then
      echo "$(stamp) stopping: machines were destroyed; their runs are here"
      exit 0
    fi
  fi
  failed="$(echo "$status" | grep 'FAILED:' | awk '{print $1}')"
  for id in $failed; do
    case " $known_failures " in *" $id "*) ;; *) echo "$(stamp) stopping: a stage or run failed on $id"; exit 2 ;; esac
  done
  down="$(echo "$status" | grep 'SSH FAILED' | awk '{print $1}' | tr '\n' ' ')"
  for id in $down; do
    case " $unreachable " in *" $id "*) echo "$(stamp) stopping: $id could not be reached twice in a row"; exit 3 ;; esac
  done
  unreachable="$down"
  sleep "$pause"
done
