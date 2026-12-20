#!/usr/bin/env bash
# Optional tool: run queued jobs strictly one at a time, for an endpoint whose rate limit is shared.
#
#     serial_queue.sh <queue-dir> [--after-pid PID ...]
#
# <queue-dir>/pending/*.sh run one at a time in name order; each moves to running/ while it runs and
# to done/<name>.rc<rc> (+ .out) afterwards; <queue-dir>/queue.log records start, end and exit code.
# Jobs are added, removed or renamed in pending/ while the runner is alive -- that is how the order
# changes without editing a running script (bash reads a script as it executes it). The runner first
# waits for every --after-pid to exit (a run already using the endpoint), pauses 60 s between jobs so
# meters and proxies close, and exits after 12 idle hours. Its PID is in <queue-dir>/runner.pid.
set -u
Q=${1:?queue dir}; shift
mkdir -p "$Q/pending" "$Q/running" "$Q/done"
echo $$ > "$Q/runner.pid"
log() { echo "[$(date '+%F %T')] $*" >> "$Q/queue.log"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --after-pid) p=$2; shift 2
      log "waiting for pid $p: $(ps -o args= -p "$p" 2>/dev/null | cut -c1-100)"
      while kill -0 "$p" 2>/dev/null; do sleep 30; done; log "pid $p exited"; sleep 60;;
    *) shift;;
  esac
done
idle=0
while [ "$idle" -lt 720 ]; do
  job=$(ls "$Q"/pending/*.sh 2>/dev/null | sort | head -n 1)
  if [ -z "$job" ]; then sleep 60; idle=$((idle + 1)); continue; fi
  idle=0; name=$(basename "$job")
  mv "$job" "$Q/running/$name"; log "start $name"
  ( cd "$Q" && bash "$Q/running/$name" ) > "$Q/running/$name.out" 2>&1; rc=$?
  mv "$Q/running/$name" "$Q/done/$name.rc$rc"; mv "$Q/running/$name.out" "$Q/done/$name.out"
  log "end $name rc=$rc"; sleep 60
done
log "idle 12 h, exiting"
