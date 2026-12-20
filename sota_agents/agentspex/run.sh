#!/usr/bin/env bash
# AgentSPEX: the agent-specific part of one ELAIPBench run.
#
#     run.sh --benchmark elaipbench --ids <ids.json> --out <run folder>
#
# Started by `python -m compare sota run agentspex elaipbench --ids ...` inside the metered and
# proxied environment (compare/metering/probe.sh), which provides OPENAI_BASE_URL (the usage meter),
# OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY, PROBE_DIR, AGENT_DIR (the patched clone),
# AGENT_VENV (its Python environment) and the variables of compare/env.sh. The egress proxy admits
# only the model endpoint. Upstream's runner loads the questions with datasets.load_dataset from the
# Hugging Face dataset KangKang625/ELAIPBench; prepare.sh has put that dataset into a local cache
# (AGENTSPEX_HF_HOME, default $COMPARE_WORK/datasets/agentspex_hf) on the host before the run, and the
# runner reads it from there in offline mode (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1).
#
# What runs: upstream src/benchmarks/elaipbench/run.py with the workflow file of this folder
# (upstream's ELAIPBench workflow with the model line, no temperature, and reasoning effort
# medium), 4 questions in parallel, --skip-eval (score.py grades), on the host (sandbox: host).
# The workflow enables no tools; the harness still opens a session to its MCP tool server at
# start, so the slim server image is started here when nothing listens on the port.
set -u
unset METER_STRIP_KEYS

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

SLUG=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) SLUG=$2; shift 2;;
    --ids)       IDS=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$SLUG" = elaipbench ] && [ -n "$IDS" ] && [ -n "$OUT" ] || { echo "usage: run.sh --benchmark elaipbench --ids <ids.json> --out <run folder>" >&2; exit 2; }
: "${AGENT_DIR:?AGENT_DIR (the patched clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
: "${OPENAI_BASE_URL:?OPENAI_BASE_URL is not set: run.sh must be started inside the metered environment}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
PY="$AGENT_VENV/bin/python"
PARALLEL=${AGENTSPEX_PARALLEL:-4}
MCP_IMAGE=${AGENTSPEX_MCP_IMAGE:-agentspex-slim:local}
MCP_PORT_=${AGENTSPEX_MCP_PORT:-8080}
HF_CACHE=${AGENTSPEX_HF_HOME:-$COMPARE_WORK/datasets/agentspex_hf}
test -d "$HF_CACHE" || { echo "refusing: no dataset cache at $HF_CACHE (prepare.sh fills it before the run)"; exit 5; }
unset HF_DATASETS_CACHE HF_HUB_CACHE HUGGINGFACE_HUB_CACHE
for p in "$PY" "$IDS" "$AGENT_DIR/src/benchmarks/elaipbench/run.py"; do test -e "$p" || { echo "refusing: missing $p"; exit 5; }; done
grep -q 'writing_min' "$AGENT_DIR/src/sandbox_vm/tools/mcp_server_tool_config.yaml" \
  || { echo "refusing: the clone does not carry patch 0001 (the writing_min profile of the MCP server)"; exit 5; }
# The harness loads the first .env it finds above its own files with override=True. One that sets
# the endpoint or the key would take every call past the usage meter.
d=$AGENT_DIR/src/harness
while [ -n "$d" ] && [ "$d" != / ]; do
  if [ -f "$d/.env" ] && grep -q -E '^(export +)?(OPENAI_BASE_URL|OPENAI_API_KEY)=' "$d/.env"; then
    echo "refusing: $d/.env sets OPENAI_BASE_URL or OPENAI_API_KEY and would override the metered endpoint"; exit 5
  fi
  d=$(dirname "$d")
done
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
test ! -e "$OUT/out" || { echo "refusing: $OUT/out exists (fresh run folders only; use a new --out)"; exit 3; }
mkdir -p "$OUT/inputs"
cp "$IDS" "$OUT/ids.json"

# The workflow file of this run: the template with the model name filled in.
YAML=$OUT/inputs/elaipbench_agent_medium.yaml
sed "s|__BACKBONE_MODEL__|$BACKBONE_MODEL|" "$HERE/elaipbench_agent_medium.template.yaml" > "$YAML"
grep -q "model: \"openai/responses/$BACKBONE_MODEL\"" "$YAML" || { echo "refusing: workflow model line missing"; exit 5; }
QIDS=$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(" ".join(str(int(i)) for i in (s["ids"] if isinstance(s, dict) else s)))' "$IDS") \
  && [ -n "$QIDS" ] || { echo "refusing: no instance ids in $IDS"; exit 5; }

# The MCP tool server. The image carries no source; the clone's src is mounted read-only. It gets
# no credential and is published on loopback only.
started_mcp=""
if ! ss -ltn | grep -q "127.0.0.1:$MCP_PORT_ "; then
  cid=$(docker run -d --rm --name "spex-mcp-$(basename "$OUT")" -p "127.0.0.1:$MCP_PORT_:8080" -v "$AGENT_DIR/src:/app/src:ro" \
        -e VM_PROFILE=writing_min -e VM_WORKSPACE=/workspace -e MCP_HOST=0.0.0.0 -e MCP_PORT=8080 -e MCP_TRANSPORT=http \
        -e MCP_BASEPATH=/mcp "$MCP_IMAGE" python3 -m sandbox_vm.mcp.server) \
    || { echo "refusing: could not start the MCP server image $MCP_IMAGE (build it from Dockerfile.slim)"; exit 3; }
  started_mcp=$cid
  # docker publishes the port before the server inside answers: wait for an HTTP reply.
  ok=""; for _ in $(seq 1 60); do
    code=$(curl -s -m 2 --noproxy '*' -o /dev/null -w '%{http_code}' "http://127.0.0.1:$MCP_PORT_/mcp/" || true)
    [ -n "$code" ] && [ "$code" != "000" ] && { ok=1; break; }; sleep 1; done
  [ -n "$ok" ] || { echo "MCP server did not answer in 60 s"; docker logs "$cid" | tail -5; docker stop "$cid" >/dev/null 2>&1; exit 3; }
fi
cleanup() { [ -n "$started_mcp" ] && docker stop "$started_mcp" >/dev/null 2>&1 || true; }
trap cleanup EXIT

rc=0
# shellcheck disable=SC2086
( cd "$AGENT_DIR" && PYTHONPATH="$AGENT_DIR/src" MCP_HOST=localhost MCP_PORT="$MCP_PORT_" MCP_BASEPATH=/mcp \
  HF_HOME="$HF_CACHE" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  "$PY" src/benchmarks/elaipbench/run.py --workflow-file "$YAML" --question-ids $QIDS \
        --max-parallel "$PARALLEL" --skip-eval --output-dir "$OUT/out" ) || rc=$?
echo "run.py exit $rc; records: $OUT/out/runs"
exit $rc
