#!/usr/bin/env bash
# GSEM on MedAgentsBench (static mode): the agent-specific part of a run.
#
#   run.sh --benchmark medagentsbench --ids <ids.json> --out <dir>
#
# Started inside the metered and proxied environment (OPENAI_BASE_URL is the usage meter,
# OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY are set), with AGENT_DIR = the patched clone and
# AGENT_VENV = its Python environment. Under the sidecar sandbox, prepare.sh has been run on the
# host first and the sandbox carries the mounts of <dir>/mounts.txt; without a sandbox this script
# calls prepare.sh itself. Optional settings (`run --env NAME=VALUE`): GSEM_MODEL (default
# $BACKBONE_MODEL), GSEM_RESUME=1, GSEM_EMBEDDING_BASE_URL (a run without a sandbox).
#
# The run: for every id, GSEM's graph retrieval over the shipped memory (top-k 5 start nodes,
# multi-start traversal), then one answering call with the retrieved experiences injected. The
# memory is read-only (static mode); instances are independent, so a stopped run can be continued
# with GSEM_RESUME=1. Records: <dir>/out/<id>/record.json.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
[ -f "$HERE/../../compare/env.sh" ] && . "$HERE/../../compare/env.sh"

ARGS=("$@"); BENCH=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids) shift 2;;
    --out) OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$BENCH" = medagentsbench ] || { echo "run.sh: this recipe runs the benchmark medagentsbench, not '$BENCH'" >&2; exit 2; }
[ -n "$OUT" ] || { echo "run.sh: --out is required" >&2; exit 2; }
[ -f "$OUT/.prepared" ] || bash "$HERE/prepare.sh" "${ARGS[@]}" || exit $?
OUT=$(cd "$OUT" && pwd)

GSEM=${AGENT_DIR:?AGENT_DIR is the patched GSEM clone}
PY=${AGENT_VENV:-$GSEM/.venv}/bin/python
MODEL=${GSEM_MODEL:-${BACKBONE_MODEL:-gpt-5.6-sol}}
IDS=$(cat "$OUT/ids.txt")

export USER="${USER:-agent}" LOGNAME="${LOGNAME:-agent}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUT/tmp"
mkdir -p "$TMPDIR" || exit 4

# The sandbox half of the tunnel to the embedding service (prepare.sh explains the two hops). It
# listens on the sandbox's own 127.0.0.1:8900; 127.0.0.1 is in NO_PROXY, so the embedding client
# connects to it directly, and the relay goes out through the egress proxy's CONNECT path.
# Without a sandbox the service is reachable directly: set GSEM_EMBEDDING_BASE_URL to it and no
# relay is started.
if [ -z "${GSEM_EMBEDDING_BASE_URL:-}" ]; then
  PX=${HTTP_PROXY#http://}
  python3 "$HERE/relay.py" --listen 127.0.0.1:8900 --target "$(cat "$OUT/relay_target")" --proxy "$PX" > "$OUT/relay_sandbox.log" 2>&1 &
  RELAY_PID=$!
  trap 'kill "$RELAY_PID" 2>/dev/null' EXIT
  python3 -c "
import socket, sys, time
for _ in range(40):
    try:
        socket.create_connection(('127.0.0.1', 8900), timeout=1).close(); sys.exit(0)
    except OSError:
        time.sleep(0.25)
sys.exit('the relay to the embedding service never came up')" || { cat "$OUT/relay_sandbox.log"; exit 11; }
  GSEM_EMBEDDING_BASE_URL=http://127.0.0.1:8900/v1
fi

# The variables of the run.
#   GSEM_ADAPTER_DIR            the gold-free instance view staged by prepare.sh
#   GSEM_MODEL                  traversal, entity extraction and answering all run on the backbone
#   GSEM_REASONING_EFFORT       medium, sent on every call (patches 0005, 0006; gsem_run.py)
#   GSEM_TRAVERSAL_MAX_TOKENS   4096 (patch 0001; upstream 256, which a reasoning model spends
#                               before its first visible token)
#   EMBEDDING_*                 the embedding endpoint and model GSEM's retrieval reads
#   LITELLM_LOCAL_MODEL_COST_MAP  keeps a dependency from fetching its price table from the network
export GSEM_ADAPTER_DIR="$OUT/bench" GSEM_DIR="$GSEM" GSEM_MODEL="$MODEL"
export GSEM_REASONING_EFFORT=medium GSEM_TRAVERSAL_MAX_TOKENS=4096
export EMBEDDING_BASE_URL="$GSEM_EMBEDDING_BASE_URL" EMBEDDING_MODEL=nvidia/NV-Embed-v2 EMBEDDING_API_KEY=dummy
export LITELLM_LOCAL_MODEL_COST_MAP=True

# The embedding endpoint must answer with 4,096-d vectors before any model call (preflight_inside.py).
"$PY" "$HERE/preflight_inside.py" || exit 3

RESUME=""; [ "${GSEM_RESUME:-0}" = 1 ] && RESUME="--resume"
# shellcheck disable=SC2086
"$PY" "$HERE/gsem_run.py" --mode static --output-dir "$OUT/out" --only "$IDS" --top-k 5 $RESUME
rc=$?
python3 "$HERE/check_records.py" "$OUT/out" "$IDS" || { [ "$rc" = 0 ] && rc=1; }
exit "$rc"
