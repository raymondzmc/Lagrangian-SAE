#!/usr/bin/env bash
# Run on the laptop, from the repository root, after `source scripts/load_env.sh`: look at the
# fleet every few minutes, bring back the runs of machines that have finished, and destroy
# those machines once every run of theirs is verified here (`fleet.py destroy --finished`
# refuses otherwise). It stops, so that someone looks, when
#
#   - the last machine with some label was destroyed (that batch of runs is on the laptop),
#   - a stage or a run failed somewhere,
#   - a machine could not be reached twice in a row,
#   - or no machine is left.
#
# LSAE_KNOWN_FAILURES="<instance ids>": failures already being handled, which should not stop it.
# LSAE_CHECKPOINTS_FOR="<labels>": finished machines with these labels also have their checkpoints
# fetched before they are destroyed, for at most five minutes each (small checkpoints only).
# LSAE_KEEP="<instance ids>": machines whose runs are fetched but which are not destroyed, because
# they are about to get another queue.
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
    for label in ${LSAE_CHECKPOINTS_FOR:-}; do
      for id in $(echo "$status" | grep ' FINISHED ' | awk -v label="$label" '$2 == label {print $1}'); do
        perl -e 'alarm shift; exec @ARGV' 300 .venv/bin/python scripts/fleet.py fetch "$id" --checkpoints 2>&1 | cut -c1-300
      done
    done
    going=""
    for id in $finished; do
      case " ${LSAE_KEEP:-} " in *" $id "*) echo "$id: finished and kept for another queue" ;; *) going="$going $id" ;; esac
    done
    gone=""
    # shellcheck disable=SC2086
    if [ -n "$going" ]; then gone="$(fleet destroy $going | cut -c1-300)"; fi   # refuses a machine whose runs are not all verified here
    echo "$gone"
    gone_ids="$(echo "$gone" | grep 'destroyed' | cut -d: -f1 | tr '\n' ' ')"
    for label in $(echo "$status" | awk '{print $2}' | sort -u); do
      left=0
      for id in $(echo "$status" | awk -v label="$label" '$2 == label {print $1}'); do
        case " $gone_ids " in *" $id "*) ;; *) left=$((left + 1)) ;; esac
      done
      if [ "$left" -eq 0 ]; then
        echo "$(stamp) stopping: every machine labelled $label is destroyed; its runs are here"
        exit 0
      fi
    done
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
