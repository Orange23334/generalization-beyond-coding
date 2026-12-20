#!/usr/bin/env bash
# REMem-I on Test of Time (ToT-Semantic): the agent-specific part of a run.
#
#   run.sh --benchmark test_of_time --ids <ids.json> --out <dir>
#
# Started inside the metered and proxied environment (OPENAI_BASE_URL is the usage meter,
# OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY are set), with AGENT_DIR = the patched clone and
# AGENT_VENV = its Python environment. Under the sidecar sandbox, prepare.sh has been run on the
# host first and the sandbox carries the mounts of <dir>/mounts.txt; without a sandbox this script
# calls prepare.sh itself.
#
# The run is examples/tot_semantic.py of the release with the operating point of the REMem paper
# (iterative variant, at most 5 agent steps, temporal fact extraction, NV-Embed-v2), question
# answering on the backbone model and fact extraction on the small model, both at reasoning effort
# medium. Predictions: <dir>/outputs/tot_semantic/tot_semantic_<id>/*/rag_results_agent_max_step_5.json
#
# Exit code: the status of tot_semantic.py | 11 relay or key missing | 12 the cache tree is not
# empty | 6 the runner ended normally but some requested id has no result file.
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
[ "$BENCH" = test_of_time ] || { echo "run.sh: this recipe runs the benchmark test_of_time, not '$BENCH'" >&2; exit 2; }
[ -n "$OUT" ] || { echo "run.sh: --out is required" >&2; exit 2; }
[ -f "$OUT/.prepared" ] || bash "$HERE/prepare.sh" "${ARGS[@]}" || exit $?
OUT=$(cd "$OUT" && pwd)

set -a
# shellcheck source=/dev/null
. "$OUT/run.env"
set +a
AGENT_DIR=${AGENT_DIR:?AGENT_DIR is the patched REMem clone}
AGENT_VENV=${AGENT_VENV:-$AGENT_DIR/.venv}
MODEL=${BACKBONE_MODEL:-gpt-5.6-sol}
EXTRACT_MODEL=${SMALL_MODEL:-gpt-5.6-luna}

# The sandbox half of the tunnel to the embedding service (prepare.sh explains the two hops). It
# listens on the sandbox's own 127.0.0.1:8900; 127.0.0.1 is in NO_PROXY, so the embedding client
# connects to it directly, and the relay goes out through the egress proxy's CONNECT path.
# Without a sandbox the service is reachable directly: set REMEM_EMBEDDING_BASE_URL to it and no
# relay is started.
if [ -z "${REMEM_EMBEDDING_BASE_URL:-}" ]; then
  PX=${HTTP_PROXY#http://}
  python3 "$HERE/relay.py" --listen 127.0.0.1:8900 --target "$(cat "$OUT/relay_target")" --proxy "$PX" > "$OUT/relay_jail.log" 2>&1 &
  RELAY_PID=$!
  trap 'kill "$RELAY_PID" 2>/dev/null' EXIT
  python3 -c "
import socket, sys, time
for _ in range(40):
    try:
        socket.create_connection(('127.0.0.1', 8900), timeout=1).close(); sys.exit(0)
    except OSError:
        time.sleep(0.25)
sys.exit('the relay to the embedding service never came up')" || { cat "$OUT/relay_jail.log"; exit 11; }
  REMEM_EMBEDDING_BASE_URL=http://127.0.0.1:8900/v1/
fi
test -n "${OPENAI_API_KEY:-}" || { echo 'refusing: OPENAI_API_KEY is empty where the agent runs'; exit 11; }

#   REMEM_EMBEDDING_BASE_URL  patch 0001's switch; the relay above.
#   REMEM_EXTRACT_MODEL       fact extraction on the small model (patch 0003's switch); --llm_name
#                             keeps question answering on the backbone model.
#   REMEM_REASONING_EFFORT    read by patch 0005 for both roles.
#   REMEM_DROP_PARAMS         patch 0002's strip list, set explicitly to its default so that only
#                             temperature is dropped and nothing inherited can drop the effort.
#   LOG_DIR                   REMem creates its log folder at import, under the clone by default;
#                             the clone is read-only.
#   TIKTOKEN_CACHE_DIR        a writable place, should a tokenizer lookup ever happen.
#   LITELLM_LOCAL_MODEL_COST_MAP  keeps a cost lookup from reaching for the network.
export PYTHONPATH=. PYTHONUNBUFFERED=1 LITELLM_LOCAL_MODEL_COST_MAP=True \
       REMEM_EMBEDDING_BASE_URL \
       REMEM_EXTRACT_MODEL="$EXTRACT_MODEL" REMEM_REASONING_EFFORT=medium \
       REMEM_DROP_PARAMS=temperature \
       LOG_DIR="$OUT/remem_logs" TIKTOKEN_CACHE_DIR="$OUT/tiktoken_cache"

# Without a sandbox there is no mount of <dir>/outputs over the clone's outputs/: link it instead.
# All of REMem's caches are relative to the working directory, which is the clone.
if [ ! "$AGENT_DIR/outputs" -ef "$OUT/outputs" ]; then
  [ -L "$AGENT_DIR/outputs" ] && rm "$AGENT_DIR/outputs"
  if [ -e "$AGENT_DIR/outputs" ]; then
    rmdir "$AGENT_DIR/outputs" 2>/dev/null || { echo "refusing: $AGENT_DIR/outputs holds an earlier run's caches; move it away" >&2; exit 12; }
  fi
  ln -s "$OUT/outputs" "$AGENT_DIR/outputs" || exit 12
fi
# A cold cache, asserted where the agent runs. Every one of REMem's caches lands under outputs/, so
# the whole tree must be empty here. Checking the tree rather than named paths also catches a cache
# path that is not listed and a mount that failed.
leftovers=$(ls -A "$AGENT_DIR/outputs" 2>/dev/null)
test -z "$leftovers" || { echo "refusing: $AGENT_DIR/outputs is not empty ($leftovers): this run would replay it"; exit 12; }
echo "[cold] $AGENT_DIR/outputs is empty: every extraction and question-answering call will reach the meter"

# -fi/-fo/-fr: the index, the extracted facts and the result file are rebuilt from scratch, so those
# three stay cold even if the tree were not empty. tot_semantic.py skips a row outright when its
# result file exists and --force_rag is absent, which would score a row without running it.
# The two prompt-keyed model caches have no such flag and are cold only because the tree is empty.
cd "$AGENT_DIR" && "$AGENT_VENV/bin/python" examples/tot_semantic.py \
     --llm_base_url "$OPENAI_BASE_URL" --llm_name "$MODEL" \
     --embedding_name nvidia/NV-Embed-v2 --indices "$OUT/indices.json" \
     --force_index_from_scratch --force_openie_from_scratch --force_rag \
     --extract_method temporal --agent_max_steps 5
rc=$?

# The record audit: the run is complete when every requested id has the result file score.py reads.
MISSING=$(python3 -c '
import glob, json, sys
out = sys.argv[1]
print(" ".join(str(i) for i in json.load(open(out + "/indices.json"))
               if not glob.glob("%s/outputs/tot_semantic/tot_semantic_%s/*/rag_results_agent_max_step_5.json" % (out, i))))' "$OUT") || exit 3
if [ -n "$MISSING" ]; then
  echo "[audit] ids with no result file: $MISSING"
  [ "$rc" != 0 ] || rc=6
else
  echo "[audit] every requested id has a result file"
fi
exit "$rc"
