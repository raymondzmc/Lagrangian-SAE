#!/bin/bash
# Runs on a rented machine each time it starts (passed to vast.ai as the on-start script).
#
# 1. Makes the machine's own variables visible to SSH sessions.
# 2. Arms a deadline: after LSAE_MAX_MINUTES the machine destroys itself, whatever else
#    has happened, so a lost connection or a dead laptop cannot leave it billing. It uses
#    the key vast.ai gives every instance, which can only act on that instance.
#
# /root/lsae-deadline.log says whether the deadline is armed. Read it on first contact:
# a machine without one is destroyed from the laptop, not used.
log=/root/lsae-deadline.log
env | grep -E '^(CONTAINER_|VAST_|GPU_COUNT=|PUBLIC_IPADDR=|LSAE_)' >> /etc/environment

minutes="${LSAE_MAX_MINUTES:-90}"
cat > /root/lsae-destroy.py <<'PY'
"""Destroy the instance this runs on, with the instance's own key."""
import os
import urllib.request

request = urllib.request.Request(
    f"https://console.vast.ai/api/v0/instances/{os.environ['CONTAINER_ID']}/",
    method="DELETE",
    headers={"Authorization": "Bearer " + os.environ["CONTAINER_API_KEY"]},
)
print(urllib.request.urlopen(request, timeout=60).read().decode())
PY

python_bin="$(command -v python3 || command -v python)"
if [ -z "$python_bin" ]; then
  echo "DEADLINE NOT ARMED: no python on this image" > "$log"
elif [ -z "${CONTAINER_ID:-}" ] || [ -z "${CONTAINER_API_KEY:-}" ]; then
  echo "DEADLINE NOT ARMED: CONTAINER_ID or CONTAINER_API_KEY is not set" > "$log"
else
  echo "deadline armed at $(date -u +%Y-%m-%dT%H:%M:%SZ): this machine destroys itself in $minutes minutes" > "$log"
  nohup sh -c "sleep $((minutes * 60)); '$python_bin' /root/lsae-destroy.py" >> "$log" 2>&1 &
fi
