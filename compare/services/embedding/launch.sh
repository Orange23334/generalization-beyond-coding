#!/usr/bin/env bash
# Start both embedding workers and the router. Each worker runs in its own virtual environment
# because the two models need incompatible library versions; see worker.py and README.md.
#
#   EMBED_SERVICE_ROOT   environments and logs; default $COMPARE_WORK/services/embedding
#                        ($ROOT/venvs/nvembed2 for NV-Embed-v2, $ROOT/.venv for the other worker and the router)
#   HF_HOME              model cache; default $COMPARE_WORK/services/hf_home
#   ROUTER_PORT          default 8900 (workers on 8901 and 8902)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/../../env.sh"
ROOT="${EMBED_SERVICE_ROOT:-$COMPARE_WORK/services/embedding}"
export HF_HOME="${HF_HOME:-$COMPARE_WORK/services/hf_home}"

start() {  # name venv port
  local name="$1" venv="$2" port="$3"
  if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "  $name already up on :$port"; return
  fi
  echo "  starting $name on :$port  (venv $venv)"
  nohup "$ROOT/$venv/bin/python" "$HERE/worker.py" --model "$name" --port "$port" \
    > "$ROOT/logs/$(echo "$name" | tr '/' '_').log" 2>&1 &
}

mkdir -p "$ROOT/logs"
start "nvidia/NV-Embed-v2"                 venvs/nvembed2 8901
start "nvidia/llama-nv-embed-reasoning-3b" .venv          8902

# Wait for both to answer /health before the router claims to be serving them.
for p in 8901 8902; do
  echo -n "  waiting on :$p "
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$p/health" >/dev/null 2>&1 && { echo "ok"; break; }
    sleep 5; echo -n "."
  done
done

exec "$ROOT/.venv/bin/python" "$HERE/router.py" \
  --worker "nvidia/NV-Embed-v2=8901" \
  --worker "nvidia/llama-nv-embed-reasoning-3b=8902" --port "${ROUTER_PORT:-8900}"
