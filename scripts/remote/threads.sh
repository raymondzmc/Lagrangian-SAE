# Sourced by the scripts that start Python on a rented machine.
#
# nproc reports the host's cores, but the container may only use the share that was
# rented (its cgroup quota). A library that starts one thread per reported core is then
# throttled and slows everything else in the container with it: on a machine reporting
# 80 cores with a quota of 15, the unit tests took over five minutes instead of 25
# seconds and the token build beside them ran at a quarter of its speed.
if [ -r /sys/fs/cgroup/cpu.max ]; then            # cgroup v2: "<quota or max> <period>"
  quota="$(cut -d' ' -f1 /sys/fs/cgroup/cpu.max)"
  period="$(cut -d' ' -f2 /sys/fs/cgroup/cpu.max)"
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then   # cgroup v1: -1 means no limit
  quota="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)"
  period="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
  if [ "$quota" -le 0 ]; then quota=max; fi
else
  quota=max
  period=100000
fi
if [ "$quota" = max ]; then cores="$(nproc 2> /dev/null || echo 8)"; else cores=$((quota / period)); fi
threads=$((cores < 8 ? cores : 8))
if [ "$threads" -lt 1 ]; then threads=1; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$threads}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$threads}"
