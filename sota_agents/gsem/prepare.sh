#!/usr/bin/env bash
# GSEM on MedAgentsBench (static mode): the host-side preparation of a run. No model call.
#
#   prepare.sh --benchmark medagentsbench --ids <ids.json> --out <dir>
#   prepare.sh --stop --out <dir>            stop the host relay after the run
#
# It runs on the host before the agent is started in the sandbox. It writes under <dir>:
#   ids.txt               the requested instance ids, comma-separated, in the order of the id file
#   bench/                the gold-free view of those instances (instances.json, dataset_adapter.py)
#   effort.json           the record of effort_payload_check.py
#   relay_target          HOST:PORT of the host relay to the embedding service; relay_host.pid, its pid
#   mounts.txt            the mounts the sandbox needs, one SRC:DST[:ro] per line
#   tmp/
#
# The embedding service. GSEM embeds every query at retrieval time (one call per instance) with
# nvidia/NV-Embed-v2 through an OpenAI-compatible embedding endpoint on the host
# (GSEM_EMBEDDING_SERVICE, default 127.0.0.1:8900; see compare/services). The sandbox admits only
# the usage meter and the egress proxy, so the embedding traffic leaves it through the proxy's
# CONNECT path and reaches the service in two hops:
#
#   GSEM (in the sandbox) --http--> relay.py on the sandbox's 127.0.0.1:8900
#                         --CONNECT <relay bind>:<port> via the egress proxy (which logs it)-->
#                         relay.py on the host's <relay bind>:<port> --tcp--> the embedding service
#
# The host relay binds GSEM_RELAY_BIND:GSEM_RELAY_PORT (default 127.0.0.2:18900), a loopback address
# nothing else uses: allowing 127.0.0.1 on the proxy would admit every loopback service of the
# machine. The egress proxy must allow that address and port (recipe: network.extra_allow); with the
# port in the entry, no other service on that address is reachable through the proxy. A CONNECT tunnel is used because the
# proxy's plain-HTTP path does not carry a large POST body intact. This matters for the result:
# GSEM's _embed_one returns [] on any error, the dense channel then scores 0.0 for every experience,
# and the run still prints answers.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

BENCH=""; IDS_FILE=""; OUT=""; STOP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids) IDS_FILE=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --stop) STOP=1; shift;;
    *) echo "prepare.sh: unknown argument $1" >&2; exit 2;;
  esac
done
refuse() { echo "refusing: $1" >&2; exit "${2:-5}"; }
[ -n "$OUT" ] || refuse "--out is required" 2
if [ "$STOP" = 1 ]; then
  [ -s "$OUT/relay_host.pid" ] && kill "$(cat "$OUT/relay_host.pid")" 2>/dev/null && echo "[gsem] host relay stopped"
  rm -f "$OUT/.prepared"
  exit 0
fi
[ "$BENCH" = medagentsbench ] || refuse "this recipe runs the benchmark medagentsbench, not '$BENCH'" 2
[ -f "$IDS_FILE" ] || refuse "no id file at '$IDS_FILE'" 2

GSEM=${AGENT_DIR:-$COMPARE_AGENTS_DIR/gsem}
VENV=${AGENT_VENV:-$GSEM/.venv}
MODEL=${GSEM_MODEL:-$BACKBONE_MODEL}
EMBED_SERVICE=${GSEM_EMBEDDING_SERVICE:-127.0.0.1:8900}    # the embedding service on the host
RELAY_BIND=${GSEM_RELAY_BIND:-127.0.0.2}                   # a loopback address nothing else uses
RELAY_PORT=${GSEM_RELAY_PORT:-18900}                       # the port network.extra_allow of recipe.yaml admits
SPEC=$COMPARE_REPO/benchmarks/medagentsbench

# The usage meter of the run is started after this script, in the same environment. It records the
# request parameters before it removes the keys named in METER_STRIP_KEYS, so with that variable set
# the log could say "medium" for calls that were forwarded without an effort.
[ -z "${METER_STRIP_KEYS:-}" ] || refuse "METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it for this run" 2

# ---- 1. the clone carries the patches this run depends on ----------------------------------------
test -x "$VENV/bin/python" || refuse "$VENV/bin/python is missing (python -m compare sota setup gsem)"
grep -q '^    kwargs\["reasoning_effort"\] = _REASONING_EFFORT' "$GSEM/src/phase3/retrieval/agent.py" \
  || refuse "src/phase3/retrieval/agent.py does not send reasoning_effort unconditionally (patches 0005, 0006)"
grep -q 'GSEM_REASONING_EFFORT", "medium").strip() or "medium"' "$GSEM/src/phase3/retrieval/agent.py" \
  || refuse "an empty GSEM_REASONING_EFFORT does not fall back to medium in agent.py (patch 0006)"
grep -q 'GSEM_OMIT_TEMPERATURE' "$GSEM/src/phase3/retrieval/agent.py" \
  && grep -q 'GSEM_TRAVERSAL_MAX_TOKENS' "$GSEM/src/phase3/retrieval/agent.py" \
  || refuse "patch 0001 (omit temperature / traversal max tokens) is not in agent.py"
grep -q "reasoning_effort=os.getenv('GSEM_REASONING_EFFORT', 'medium').strip() or 'medium'" \
     "$GSEM/src/phase3/retrieval/find_start_two_stage.py" \
  || refuse "find_start_two_stage.py's entity extractor does not pass reasoning_effort (patches 0005, 0006)"

# ---- 2. the memory: rebuilt embedding cache and staged entity graph (NOTES.md) -------------------
python3 "$HERE/check_embedding_cache.py" "$GSEM" || refuse "the embedding cache of the memory is not the rebuilt one" 5
test -f "$GSEM/src/phase3/retrieval/data/entity_graph.json" \
  || refuse "src/phase3/retrieval/data/entity_graph.json is missing: without it the entity channel is dropped with only a log line (NOTES.md, FindStartTwoStage.setup_data)"

# ---- 3. the embedding service is up and serves the model at the cache's dimension -----------------
python3 "$HERE/check_embedding_service.py" "$EMBED_SERVICE" || refuse "see above" 7
ss -ltn | grep -q "$RELAY_BIND:" && refuse "something already listens on $RELAY_BIND; the relay needs an address nothing else uses (GSEM_RELAY_BIND)" 7

# ---- 4. reasoning_effort reaches the wire at the three call sites (capture server; no model) ------
mkdir -p "$OUT/tmp" "$OUT/bench"
OUT=$(cd "$OUT" && pwd)
( cd "$OUT" && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" "$HERE/effort_payload_check.py" \
      "$GSEM" "$HERE/gsem_run.py" "$MODEL" "$OUT/effort.json" 2>&1 | grep -v 'HTTP Request:' ) \
  || refuse "reasoning_effort is not on the wire at one of GSEM's three call sites"

# ---- 5. the gold-free instance view ----------------------------------------------------------------
# The agent's sandbox gets question, options, dataset and realidx of the requested ids and nothing
# else; the benchmark folder (with the answer key) is not mounted.
IDS=$(python3 "$HERE/read_ids.py" "$IDS_FILE" | tr ' ' ',') || refuse "cannot read ids from $IDS_FILE" 6
[ -n "$IDS" ] || refuse "$IDS_FILE names no ids" 6
PYTHONPATH="$COMPARE_REPO${PYTHONPATH:+:$PYTHONPATH}" \
python3 "$HERE/stage_instances.py" "$SPEC/dataset_adapter.py" "$IDS" "$OUT/bench/instances.json" "$(basename "$IDS_FILE")" \
  || refuse "the gold-free instance view was not written" 6
cp "$HERE/gold_free_adapter.py" "$OUT/bench/dataset_adapter.py"
echo "$IDS" > "$OUT/ids.txt"

# ---- 6. the host half of the tunnel ---------------------------------------------------------------
RP=$RELAY_PORT
setsid nohup python3 "$HERE/relay.py" --listen "$RELAY_BIND:$RP" --target "$EMBED_SERVICE" > "$OUT/relay_host.log" 2>&1 < /dev/null &
echo $! > "$OUT/relay_host.pid"
for _ in $(seq 1 20); do ss -ltn | grep -q "$RELAY_BIND:$RP" && break; sleep 0.5; done
ss -ltn | grep -q "$RELAY_BIND:$RP" || { cat "$OUT/relay_host.log"; refuse "the host relay did not bind $RELAY_BIND:$RP" 10; }
echo "$RELAY_BIND:$RP" > "$OUT/relay_target"
echo "[gsem] host relay pid $(cat "$OUT/relay_host.pid") on $RELAY_BIND:$RP -> $EMBED_SERVICE (stop it with: prepare.sh --stop --out $OUT)"

# ---- 7. the mounts of the sandbox -----------------------------------------------------------------
# The clone (with the memory) and the interpreter are read-only; the run folder is the only
# writable path. The benchmark folder and the emitted tasks are not mounted.
PYHOME=$(sed -n 's/^home *= *//p' "$VENV/pyvenv.cfg" 2>/dev/null | head -1)
{
  echo "$GSEM:$GSEM:ro"
  case "$VENV" in "$GSEM"/*) ;; *) echo "$VENV:$VENV:ro";; esac
  [ -n "$PYHOME" ] && echo "$(dirname "$PYHOME"):$(dirname "$PYHOME"):ro"
  echo "$OUT:$OUT"
  echo "$HERE:$HERE:ro"
  echo "$COMPARE_REPO/compare:$COMPARE_REPO/compare:ro"
} > "$OUT/mounts.txt"
date -u +%FT%TZ > "$OUT/.prepared"
echo "[gsem] prepared $OUT (mounts in mounts.txt; ids $IDS)"
