#!/bin/bash
# Runs on a rented machine each time it starts (passed to vast.ai as the on-start script).
#
# 1. Makes the machine's own variables visible to SSH sessions.
# 2. Arms a deadline: after LSAE_MAX_MINUTES the machine destroys itself, whatever else
#    has happened, so a lost connection or a dead laptop cannot leave it billing. It uses
#    the key vast.ai gives every instance, which can only act on that instance.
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
nohup sh -c "sleep $((minutes * 60)); '$python_bin' /root/lsae-destroy.py" > /root/lsae-deadline.log 2>&1 &
echo "deadline armed: this machine destroys itself in $minutes minutes" >> /root/lsae-deadline.log
