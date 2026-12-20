#!/bin/bash
# Optional tool: stop listed runs before a disk fills up, so that no instance dies half-written and
# the usage meter never drops body capture (it stops capturing below METER_BODY_MIN_FREE_GB).
#
#     DISK_PATH=<mount point or folder> disk_sentinel.sh <targets file>
#
# Every 60 s this checks the free space of DISK_PATH (default: $COMPARE_WORK, else the current
# folder); when less than DISK_MIN_GB (20) is free it stops each run listed in the targets file,
# writes a HOLD line to DISK_LOG and exits. Lines of the targets file:
#   <label> pgid <pgid file> <substring the group leader's cmdline must contain>   -> kill -TERM -- -<pgid>
#   <label> go <go file>                                                         -> rm the go file (the run holds itself)
# It never kills by pattern: a group is signalled only through its recorded pgid, and only if the
# leader's cmdline still holds the expected substring. Resume afterwards with each run's own resume path.
set -u
T=${1:?usage: disk_sentinel.sh <targets file>}
MIN=${DISK_MIN_GB:-20}
DISK=${DISK_PATH:-${COMPARE_WORK:-.}}
LOG=${DISK_LOG:-$DISK/disk_sentinel.log}
log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
log "START pid $$ min ${MIN} GB on $DISK, targets $T"
while :; do
  free=$(df -B1G --output=avail "$DISK" | tail -1 | tr -d ' ')
  if [ "$free" -lt "$MIN" ]; then
    log "HOLD: $DISK has ${free} GB free (< ${MIN} GB); stopping the listed runs"
    grep -v '^#' "$T" | while read -r label kind a b; do
      [ -n "${label:-}" ] || continue
      case "$kind" in
        pgid) pg=$(cat "$a" 2>/dev/null)
              if [ -n "$pg" ] && tr '\0' ' ' < /proc/$pg/cmdline 2>/dev/null | grep -qF -- "$b"; then
                kill -TERM -- -"$pg" && log "TERM $label process group $pg"
              else log "skip $label: group ${pg:-?} is gone or its leader is not '$b'"; fi ;;
        go)   if [ -e "$a" ]; then rm -f -- "$a" && log "removed go file $a ($label)"; else log "skip $label: no go file $a"; fi ;;
        *)    log "skip $label: unknown kind $kind" ;;
      esac
    done
    exit 0
  fi
  sleep 60
done
