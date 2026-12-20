#!/usr/bin/env bash
# ARK on STaRK-PrimeKG: the host-side preparation of a run. No model call, no network.
#
#   prepare.sh --benchmark stark --ids <ids.json> --out <dir>
#
# It runs on the host BEFORE the agent is started in the sandbox, because it reads the question file
# with its answers and the agent must not. It writes under <dir>:
#   inputs/ids.json          {"k", "instances", "query_ids"}: instance i = the i-th line of test.index
#   inputs/qa_prime/         stark_qa/stark_qa.csv with every answer_ids emptied, split/test.index
#   run.env                  the settings run.sh reads (the sandbox forwards no other variables)
#   experiments/             ARK's results tree (mounted over the clone's data/experiments)
#   mounts.txt               the mounts the sandbox needs, one SRC:DST[:ro] per line
#
# Gold does not enter the sandbox. ARK's loader reads `answer_ids` out of stark_qa.csv and main.py
# copies it into every saved record; that file is the answer key of all 11,204 PRIME queries. ARK
# runs no model-written code and none of its four tools can open a file, but that is a property of
# the agent, not of the boundary. So the question file without answers is mounted OVER the real one.
# The records of a run therefore carry "answer_indices": []; score.py reads gold elsewhere.
#
# Variables: AGENT_DIR (the patched clone, with data/graphs/prime/{nodes,edges}.parquet and the
# BM25 index data/graphs/prime/index built), AGENT_VENV, COMPARE_WORK. $AGENT_DIR/data/qa/prime must
# hold or link to the STaRK PRIME QA folder (stark_qa/stark_qa.csv, split/test.index).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

BENCH=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids) IDS=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    *) echo "prepare.sh: unknown argument $1" >&2; exit 2;;
  esac
done
refuse() { echo "refusing: $1" >&2; exit "${2:-5}"; }
[ "$BENCH" = stark ] || refuse "this recipe runs the benchmark stark, not '$BENCH'" 2
[ -f "$IDS" ] || refuse "no ids file at '$IDS'" 2
[ -n "$OUT" ] || refuse "--out is required" 2
mkdir -p "$OUT/inputs" "$OUT/experiments" && OUT=$(cd "$OUT" && pwd)
# The usage meter of the run is started after this script, in the same environment. A strip list
# (METER_STRIP_KEYS) would remove request keys, reasoning_effort among them, before the call is
# forwarded, while the usage log still shows the request as the agent sent it.
[ -z "${METER_STRIP_KEYS:-}" ] || refuse "METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it, the run sends its requests unchanged"

ARK=${AGENT_DIR:-$COMPARE_AGENTS_DIR/ark}
AGENT_VENV=${AGENT_VENV:-$ARK/.venv}
test -f "$ARK/main.py" -a -f "$ARK/utils.py" || refuse "no ARK clone at $ARK" 2
QA=$(readlink -f "$ARK/data/qa/prime")          # the path the loader resolves; the mount goes there
test -d "$QA/stark_qa" -a -f "$QA/split/test.index" || refuse "no STaRK PRIME QA folder at $ARK/data/qa/prime" 2
test -x "$AGENT_VENV/bin/python" || refuse "no Python environment at $AGENT_VENV"
PYHOME=$(sed -n 's/^home *= *//p' "$AGENT_VENV/pyvenv.cfg" 2>/dev/null | head -1)
test -d "$PYHOME" || refuse "the interpreter home named in $AGENT_VENV/pyvenv.cfg is missing"
PYHOME=$(dirname "$PYHOME")
test -f "$ARK/data/graphs/prime/nodes.parquet" || refuse "the PRIME graph is not preprocessed ($ARK/data/graphs/prime/nodes.parquet)"
# The BM25 index is created by ARK the first time the graph is loaded. Inside the sandbox the clone
# is read-only, so it has to exist before the run; the index folder itself is mounted writable
# because the search library takes a lock file to open it.
test -d "$ARK/data/graphs/prime/index" || refuse "the BM25 index is not built at $ARK/data/graphs/prime/index"

# ids, and the question file without answers
python3 "$HERE/prepare_inputs.py" "$IDS" "$QA" "$OUT" > "$OUT/inputs/ids.csv" || refuse "id mapping / sanitiser failed" 6
echo "[ark] instances $(cat "$OUT/inputs/ids.csv")"

# The sandbox forwards the endpoint and proxy variables only, so everything else run.sh needs is written here.
for kv in "AGENT_DIR=$ARK" "AGENT_VENV=$AGENT_VENV" "BACKBONE_MODEL=$BACKBONE_MODEL" \
          "ARK_INSTANCE_INDICES=$(cat "$OUT/inputs/ids.csv")" \
          "ARK_PREFLIGHT_FORBIDDEN=$QA/stark_qa/stark_qa_human_generated_eval.csv:${STARK_INSTANCES:-$COMPARE_WORK/instances/stark}"; do
  printf '%s=%q\n' "${kv%%=*}" "${kv#*=}"
done > "$OUT/run.env"

# Mounts, innermost last:
#   the clone, read-only              code and, when it lies inside, the environment
#   the index, writable               the search library writes a lock file; the rest stays read-only
#   inputs/qa_prime -> the QA folder  the question file without answers, mounted over the real one.
#                                     The real stark_qa.csv is never mounted.
#   the interpreter home, read-only
#   experiments -> data/experiments   the results tree of this run
#   the run folder
{
  echo "$ARK:$ARK:ro"
  case "$AGENT_VENV" in "$ARK"/*) ;; *) echo "$AGENT_VENV:$AGENT_VENV:ro";; esac
  echo "$ARK/data/graphs/prime/index:$ARK/data/graphs/prime/index"
  echo "$OUT/inputs/qa_prime:$QA:ro"
  echo "$PYHOME:$PYHOME:ro"
  # the interpreter home may be an alias (a symlink) of the versioned folder: mount that one too
  [ "$(readlink -f "$PYHOME")" = "$PYHOME" ] || echo "$(readlink -f "$PYHOME"):$(readlink -f "$PYHOME"):ro"
  echo "$OUT/experiments:$ARK/data/experiments"
  echo "$OUT:$OUT"
  echo "$HERE:$HERE:ro"
  echo "$COMPARE_REPO/compare:$COMPARE_REPO/compare:ro"
} > "$OUT/mounts.txt"
date -u +%FT%TZ > "$OUT/.prepared"
echo "[ark] prepared $OUT (mounts in mounts.txt)"
