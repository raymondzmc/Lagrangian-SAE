#!/bin/bash
# Runs on a rented machine each time it starts (passed to vast.ai as the on-start script).
#
# Arms a deadline: after LSAE_MAX_MINUTES the machine destroys itself, whatever else has
# happened, so a lost connection or a dead laptop cannot leave it billing. It uses the
# key vast.ai gives every instance, which can only act on that instance.
#
# /root/lsae-deadline.log says whether the deadline is armed; it says so only once the
# sleeper is seen running. Read it on first contact: a machine without a deadline is
# destroyed from the laptop, not used.
log=/root/lsae-deadline.log
minutes="${LSAE_MAX_MINUTES:-90}"

# The instance's id and key, readable by root only, for running the destroy script by hand:
#   env $(cat /root/lsae-instance.env) python3 /root/lsae-destroy.py
# They are kept out of /etc/environment so that printing a session's environment shows no key.
umask 077
printf 'CONTAINER_ID=%s\nCONTAINER_API_KEY=%s\n' "${CONTAINER_ID:-}" "${CONTAINER_API_KEY:-}" > /root/lsae-instance.env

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
  : > "$log"
  nohup sh -c "sleep $((minutes * 60)); '$python_bin' /root/lsae-destroy.py" >> "$log" 2>&1 &
  sleeper=$!
  sleep 1
  if kill -0 "$sleeper" 2> /dev/null; then
    echo "deadline armed at $(date -u +%Y-%m-%dT%H:%M:%SZ): this machine destroys itself in $minutes minutes" >> "$log"
  else
    echo "DEADLINE NOT ARMED: the sleeper did not start" >> "$log"
  fi
fi
