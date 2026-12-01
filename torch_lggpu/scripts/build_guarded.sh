#!/bin/sh
# Guarded torch_cpu build for Gate 0.
#
# Why this file exists: two --j 24 builds of torch_cpu were killed by the host
# OOM killer on 2026-11-25 (31 GiB host).  PyTorch's generated translation
# units are heavy and their peak RSS is not bounded by anything, so the job
# count has to come from measured memory, not from nproc.  The policy is the
# one this workspace already uses for LLVM/Mesa (lg200-llvm/tools/build_limits.sh:
# 2 GiB base + 1.5 GiB per job, refuse when short), with a stricter per-job
# figure because torch_cpu TUs are bigger, and a watchdog that stops the build
# before the kernel OOM killer does.
#
# Usage:  JOBS=4 sh build_guarded.sh
#         (JOBS unset: computed as (MemAvailable - 2 GiB) / PER_JOB)
set -u

PER_JOB_MB=${PER_JOB_MB:-2560}   # measured per cc1plus peak for torch_cpu TUs, rounded up
FLOOR_MB=${FLOOR_MB:-3072}       # stop when MemAvailable drops below this
BASE_MB=2048

EXT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${PYTORCH_SRC:-$(cd "$EXT/.." && pwd)}
BUILD=${PYTORCH_BUILD:-$SRC/build-loongarch64}
TARGET=${TARGET:-torch_cpu}
LOG=${LOG:-$BUILD/build-guarded.log}
export QEMU_LD_PREFIX=/var/ab/cross-root/loongarch64
export LD_LIBRARY_PATH=/opt/abcross/loongarch64/lib/gcc/loongarch64-aosc-linux-gnu/15.3.0/../../../../loongarch64-aosc-linux-gnu/lib

avail_mb() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }

if [ -z "${JOBS:-}" ]; then
  a=$(avail_mb)
  JOBS=$(( (a - BASE_MB) / PER_JOB_MB ))
  [ "$JOBS" -gt 16 ] && JOBS=16
  [ "$JOBS" -lt 1 ] && JOBS=1
fi

a=$(avail_mb)
need=$(( BASE_MB + JOBS * PER_JOB_MB ))
if [ "$a" -lt "$need" ]; then
  echo "refused: available ${a} MiB, need ${need} MiB for -j ${JOBS}" >&2
  exit 1
fi
echo "jobs=$JOBS  per_job=${PER_JOB_MB}MiB  available=${a}MiB  floor=${FLOOR_MB}MiB  $(date -Is)" | tee -a "$LOG"

setsid cmake --build "$BUILD" --target "$TARGET" -j "$JOBS" >> "$LOG" 2>&1 &
bp=$!

peak_job=0; peak_sum=0; min_avail=999999; killed=0
while kill -0 "$bp" 2>/dev/null; do
  # Every cc1plus/ld child of this build: sum and max RSS (KiB).
  set -- $(ps -eo rss=,comm= 2>/dev/null | awk '$2 ~ /^(cc1plus|cc1|ld|collect2)$/ {s+=$1; if($1>m)m=$1} END {print s+0, m+0}')
  sum=$1; mx=$2
  [ "$mx" -gt "$peak_job" ] && peak_job=$mx
  [ "$sum" -gt "$peak_sum" ] && peak_sum=$sum
  a=$(avail_mb)
  [ "$a" -lt "$min_avail" ] && min_avail=$a
  if [ "$a" -lt "$FLOOR_MB" ]; then
    echo "WATCHDOG: available ${a} MiB < ${FLOOR_MB} MiB; killing build" | tee -a "$LOG"
    kill -TERM -"$bp" 2>/dev/null
    killed=1
    break
  fi
  sleep 5
done
wait "$bp" 2>/dev/null; rc=$?

echo "---- summary ----" | tee -a "$LOG"
printf 'rc=%s killed_by_watchdog=%s jobs=%s\npeak_single_job=%d MiB  peak_sum=%d MiB  min_available=%d MiB\n' \
  "$rc" "$killed" "$JOBS" $((peak_job/1024)) $((peak_sum/1024)) "$min_avail" | tee -a "$LOG"
ls -la "$BUILD"/lib/libtorch_cpu.so 2>/dev/null | tee -a "$LOG"
exit "$rc"
