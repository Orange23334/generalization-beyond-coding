#!/usr/bin/env bash
# REMem-I on Test of Time (ToT-Semantic): the host-side preparation of a run. No model call.
#
#   prepare.sh --benchmark test_of_time --ids <ids.json> --out <dir>
#   prepare.sh --stop --out <dir>            stop the host relay after the run
#
# It runs on the host before the agent is started in the sandbox. It writes under <dir>:
#   indices.json          the requested instance ids (row indices of tot_semantic.json), a JSON list
#   outputs/              an EMPTY tree, mounted over the clone's outputs/ (all of REMem's caches)
#   effort_wire.json      the record of check_effort_on_wire.py
#   relay_target          HOST:PORT of the host relay to the embedding service; relay_host.pid, its pid
#   mounts.txt            the mounts the sandbox needs, one SRC:DST[:ro] per line
#   run.env               the settings run.sh reads (the sandbox forwards no other variables)
#   remem_logs/  tiktoken_cache/
#
# The embedding service. REMem embeds with nvidia/NV-Embed-v2 through an OpenAI-compatible embedding
# endpoint on the host (REMEM_EMBEDDING_SERVICE, default 127.0.0.1:8900; see compare/services). The
# sandbox admits only the usage meter and the egress proxy, so the embedding traffic leaves the
# sandbox through the proxy's CONNECT path and reaches the service in two hops:
#
#   REMem (in the sandbox) --http--> relay.py on the sandbox's 127.0.0.1:8900
#                          --CONNECT <relay bind>:<port> via the egress proxy (which logs it)-->
#                          relay.py on the host's <relay bind>:<port> --tcp--> the embedding service
#
# The host relay binds REMEM_RELAY_BIND (default 127.0.0.2), a loopback address nothing else uses,
# because the egress proxy allows hosts and not ports: allowing 127.0.0.1 would admit every loopback
# port of the machine. The egress proxy must allow that one address (recipe: network.extra_allow).
# A CONNECT tunnel is used rather than plain HTTP through the proxy because the proxy's plain-HTTP
# path does not carry a large POST body intact.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

BENCH=""; IDS=""; OUT=""; STOP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids) IDS=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --stop) STOP=1; shift;;
    *) echo "prepare.sh: unknown argument $1" >&2; exit 2;;
  esac
done
refuse() { echo "refusing: $1" >&2; exit "${2:-5}"; }
[ -n "$OUT" ] || refuse "--out is required" 2
if [ "$STOP" = 1 ]; then
  [ -s "$OUT/relay_host.pid" ] && kill "$(cat "$OUT/relay_host.pid")" 2>/dev/null && echo "[remem] host relay stopped"
  exit 0
fi
[ "$BENCH" = test_of_time ] || refuse "this recipe runs the benchmark test_of_time, not '$BENCH'" 2
[ -f "$IDS" ] || refuse "no ids file at '$IDS'" 2
# The usage meter of the run is started after this script, in the same environment. A strip list
# (METER_STRIP_KEYS) would remove request keys, reasoning_effort among them, before the call is
# forwarded, while the usage log still shows the request as the agent sent it.
[ -z "${METER_STRIP_KEYS:-}" ] || refuse "METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it, the run sends its requests unchanged"

AGENT_DIR=${AGENT_DIR:-$COMPARE_AGENTS_DIR/remem}
AGENT_VENV=${AGENT_VENV:-$AGENT_DIR/.venv}
EMBED_SERVICE=${REMEM_EMBEDDING_SERVICE:-127.0.0.1:8900}   # the embedding service on the host
RELAY_BIND=${REMEM_RELAY_BIND:-127.0.0.2}                  # a loopback address nothing else uses

# ---- 1. never append to an existing run --------------------------------------------------------
# REMem keeps five caches under outputs/ (two prompt-keyed model caches with no force flag, an
# embedding cache, the per-sample index, the result file). A run that finds them answers from disk
# and makes no model call, so a run starts from an empty tree and this script does not resume.
test ! -e "$OUT/outputs" || test -z "$(ls -A "$OUT/outputs")" || refuse "$OUT/outputs is not empty; a run starts from an empty cache tree (use a new --out)" 3
mkdir -p "$OUT/outputs" "$OUT/remem_logs" "$OUT/tiktoken_cache" || exit 9
OUT=$(cd "$OUT" && pwd)

# ---- 2. the clone is the patched one ------------------------------------------------------------
test -x "$AGENT_VENV/bin/python" || refuse "$AGENT_VENV/bin/python is missing"
test -f "$AGENT_DIR/reproduce/dataset/tot/tot_semantic.json" || refuse "the ToT dataset that ships with REMem is missing in $AGENT_DIR"
# patch 0004: the per-sample index is keyed by the dataset row, so one row cannot answer from another row's graph
grep -q "sample.get('_dataset_idx', sample_idx)" "$AGENT_DIR/examples/tot_semantic.py" \
  || refuse "the per-sample index is not keyed by the dataset row (patch 0004)"
# patch 0005: unset and empty both mean medium, the field is always sent, and it is part of the cache key
grep -q 'REMEM_REASONING_EFFORT", "medium").strip() or "medium"' "$AGENT_DIR/src/remem/llm/openai_gpt.py" \
  || refuse "openai_gpt.py does not resolve REMEM_REASONING_EFFORT with empty-means-medium (patch 0005)"
grep -q '"reasoning_effort": reasoning_effort,' "$AGENT_DIR/src/remem/llm/openai_gpt.py" \
  || refuse "the prompt-keyed cache key does not carry reasoning_effort (patch 0005)"
PYHOME=$(sed -n 's/^home *= *//p' "$AGENT_VENV/pyvenv.cfg" 2>/dev/null | head -1)
test -d "$PYHOME" || refuse "the interpreter home named in $AGENT_VENV/pyvenv.cfg is missing"
PYHOME=$(dirname "$PYHOME")

# ---- 3. the reasoning effort reaches the request body from both roles (no model call) -----------
# REMEM_DROP_PARAMS (patch 0002) strips named request keys; an inherited value naming
# reasoning_effort would strip the setting. Clear it here; run.sh sets it explicitly.
unset REMEM_DROP_PARAMS
WIRE_TMP=$(mktemp -d) || exit 9
( cd "$WIRE_TMP" && env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy NO_PROXY=127.0.0.1,localhost \
  LOG_DIR="$WIRE_TMP/logs" OPENAI_API_KEY=dummy-no-endpoint \
  SMALL_MODEL="$SMALL_MODEL" BACKBONE_MODEL="$BACKBONE_MODEL" \
  "$AGENT_VENV/bin/python" "$HERE/check_effort_on_wire.py" "$WIRE_TMP" "$WIRE_TMP/effort_wire.json" ) \
  || { rm -rf "$WIRE_TMP"; refuse "the wire check failed (see above); the reasoning effort is not reaching the request body"; }
cp "$WIRE_TMP/effort_wire.json" "$OUT/effort_wire.json" || { rm -rf "$WIRE_TMP"; refuse "could not keep the wire record" 9; }
rm -rf "$WIRE_TMP"

# ---- 4. the ids: a JSON list, or an object with the key "ids" -----------------------------------
python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
ids = [int(x) for x in (d['ids'] if isinstance(d, dict) else d)]
assert ids and all(0 <= i < 2800 for i in ids), 'an id is outside 0..2799'
assert len(set(ids)) == len(ids), 'an id is repeated'
json.dump(ids, open(sys.argv[2], 'w'))
print('[remem] %d instances' % len(ids))" "$IDS" "$OUT/indices.json" || refuse "could not read the ids from $IDS" 6

# ---- 5. the embedding service is up and serves the model REMem asks for --------------------------
python3 - "$EMBED_SERVICE" <<'PY' || exit 8
import json, sys, urllib.request
host = sys.argv[1]
try:
    served = json.load(urllib.request.urlopen(f"http://{host}/v1/models", timeout=10))
except Exception as e:
    print(f"refusing: the embedding service at {host} is not answering ({type(e).__name__}: {e})."); sys.exit(1)
names = [m.get("id") for m in served.get("data", [])]
if "nvidia/NV-Embed-v2" not in names:
    print(f"refusing: the embedding service at {host} serves {names}, not nvidia/NV-Embed-v2"); sys.exit(1)
print(f"[remem] embedding service {host} serves {names}")
PY

# ---- 6. the host half of the tunnel ---------------------------------------------------------------
RP=$(python3 -c "import socket,sys;s=socket.socket();s.bind((sys.argv[1],0));print(s.getsockname()[1]);s.close()" "$RELAY_BIND")
setsid nohup python3 "$HERE/relay.py" --listen "$RELAY_BIND:$RP" --target "$EMBED_SERVICE" > "$OUT/relay_host.log" 2>&1 < /dev/null &
echo $! > "$OUT/relay_host.pid"
for _ in $(seq 1 20); do ss -ltn | grep -q "$RELAY_BIND:$RP" && break; sleep 0.5; done
ss -ltn | grep -q "$RELAY_BIND:$RP" || { cat "$OUT/relay_host.log"; refuse "the host relay did not bind $RELAY_BIND:$RP" 10; }
echo "$RELAY_BIND:$RP" > "$OUT/relay_target"
echo "[remem] host relay pid $(cat "$OUT/relay_host.pid") on $RELAY_BIND:$RP -> $EMBED_SERVICE (stop it with: prepare.sh --stop --out $OUT)"

# ---- 7. the mounts of the sandbox -----------------------------------------------------------------
# The clone is read-only; the empty outputs tree is mounted over the clone's outputs/, the only
# writable path inside the clone. The benchmark folder and the emitted tasks are not mounted.
# The clone's own copy of the dataset (reproduce/dataset/tot/tot_semantic.json) carries the labels:
# REMem's runner reads them to compute its own score, and that file is the agent's input as released.
{
  echo "$AGENT_DIR:$AGENT_DIR:ro"
  case "$AGENT_VENV" in "$AGENT_DIR"/*) ;; *) echo "$AGENT_VENV:$AGENT_VENV:ro";; esac
  echo "$OUT/outputs:$AGENT_DIR/outputs"
  echo "$PYHOME:$PYHOME:ro"
  # the interpreter home may be an alias (a symlink) of the versioned folder: mount that one too
  [ "$(readlink -f "$PYHOME")" = "$PYHOME" ] || echo "$(readlink -f "$PYHOME"):$(readlink -f "$PYHOME"):ro"
  echo "$OUT:$OUT"
  echo "$HERE:$HERE:ro"
  echo "$COMPARE_REPO/compare:$COMPARE_REPO/compare:ro"
} > "$OUT/mounts.txt"
for kv in "AGENT_DIR=$AGENT_DIR" "AGENT_VENV=$AGENT_VENV" "BACKBONE_MODEL=$BACKBONE_MODEL" "SMALL_MODEL=$SMALL_MODEL"; do
  printf '%s=%q\n' "${kv%%=*}" "${kv#*=}"
done > "$OUT/run.env"
date -u +%FT%TZ > "$OUT/.prepared"
echo "[remem] prepared $OUT (mounts in mounts.txt)"
