#!/usr/bin/env bash
# ASTRA on SSTQA (Chinese split): the agent-specific part of a run.
#
#   run.sh --benchmark sstqa_zh --ids <ids.json> --out <dir>
#
# Started inside the metered and proxied environment (OPENAI_BASE_URL is the usage meter,
# OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY are set), with AGENT_DIR = the patched clone and
# AGENT_VENV = its Python environment. Under the sidecar sandbox, prepare.sh has been run on the
# host first and the sandbox carries the mounts of <dir>/mounts.txt; without a sandbox this
# script calls prepare.sh itself.
#
# Two stages, both part of ASTRA's headline configuration (Adaptive Selection):
#   1. tableqa.py --dataset sstqa, once per id: table-to-tree and TreeQA on the backbone model at
#      reasoning effort medium, path retrieval on a local Multilingual-E5-Large. Each id leaves
#      one record file with a textual answer and a symbolic answer.
#   2. the selector (sstqa_zh_select.py) on the small model: one call per id, answer A (symbolic)
#      or answer B (textual). No gold answer is in reach of either stage.
#
# Why one invocation per id: tableqa.py selects rows with --start-index/--end-index and has no id
# list, and a sample is not a range. One record file per id also makes the run resumable: an id
# whose record exists is skipped.
#
# Settings (pass them with `run --env NAME=VALUE`; the sandbox forwards no other variables):
#   SSTQA_REASONING_EFFORT   effort of stage 1 (default medium; explicitly empty sends none)
# The locations (SSTQA_SOURCE_ROOT, HF_HOME, ASTRA_E5_PATH, ASTRA_TIKTOKEN_CACHE) are read by prepare.sh.
#
# Exit code: 0 every requested id has a record and a pick | 2 a bad argument | 3 preflight or
# selector failure | 6 some id has no record after stage 1. Other codes of stage 2 are those of
# sstqa_zh_select.py (4 an id without a record, 5 the selector prompt changed, 6 a misaligned row).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
[ -f "$HERE/../../compare/env.sh" ] && . "$HERE/../../compare/env.sh"

ARGS=("$@"); BENCH=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids) IDS=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$BENCH" = sstqa_zh ] || { echo "run.sh: this recipe runs the benchmark sstqa_zh, not '$BENCH'" >&2; exit 2; }
[ -n "$OUT" ] || { echo "run.sh: --out is required" >&2; exit 2; }
[ -f "$OUT/.prepared" ] || bash "$HERE/prepare.sh" "${ARGS[@]}" || exit $?
OUT=$(cd "$OUT" && pwd)

set -a
# shellcheck source=/dev/null
. "$OUT/run.env"
set +a
AGENT_DIR=${AGENT_DIR:?AGENT_DIR is the patched ASTRA clone}
AGENT_VENV=${AGENT_VENV:-$AGENT_DIR/.venv}
PY=$AGENT_VENV/bin/python
MODEL=${BACKBONE_MODEL:-gpt-5.6-sol}
SELECTOR_MODEL=${SMALL_MODEL:-gpt-5.6-luna}
# `-` and not `:-`: SSTQA_REASONING_EFFORT= (explicitly empty) means "send nothing", which is patch
# 0002's own convention (it tests .strip()) and is upstream behaviour.
EFFORT=${SSTQA_REASONING_EFFORT-medium}
SPLIT=SSTQA-zh
IDS_SPACE=$("$PY" -c "import json,sys; print(' '.join(str(i) for i in json.load(open(sys.argv[1]))['ids']))" "$OUT/inputs/ids.json") || exit 2

# ---- stage 1: table-to-tree and TreeQA, once per id -------------------------------------------
(
  export USER="${USER:-compare}" LOGNAME="${LOGNAME:-${USER:-compare}}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export TMPDIR="$OUT/tmp" TIKTOKEN_CACHE_DIR="$OUT/tiktoken_cache"
  export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
  export ASTRA_EMBEDDING_MODEL_PATH ASTRA_PREFLIGHT_FORBIDDEN
  export ASTRA_DATASET_DIR="$OUT/inputs/dataset" ASTRA_SSTQA_SPLIT=$SPLIT
  export ASTRA_CACHE_ROOT="$OUT/tree_cache"
  # ASTRA_TIMEOUT_MS from the start: the client's 30 s default is shorter than a table-to-tree call
  # on a reasoning model, and a timed-out table loses every question on it.
  export ASTRA_TIMEOUT_MS=600000 ASTRA_OMIT_TEMPERATURE=1 ASTRA_REASONING_EFFORT=$EFFORT
  unset ASTRA_EMBEDDING_MODEL_NAME ASTRA_EMBEDDING_BASE_URL ASTRA_EMBEDDING_API_KEY
  unset ASTRA_MAX_TOKENS      # patch 0001's cap on the output tokens; the run keeps the release's 16384
  mkdir -p "$OUT/tmp" || exit 4
  "$PY" "$HERE/preflight_inside.py" || exit 3
  cd "$AGENT_DIR" || exit 3
  for i in $IDS_SPACE; do
    if ls "$AGENT_DIR"/record/batch_qa_results_sstqa_"${i}-${i}"_*.json >/dev/null 2>&1; then
      echo "[item] $i SKIP (a record for it already exists)"
      printf '%s\t%s\t%s\n' "$i" skip "$(date +%T)" >> "$OUT/items.tsv"; continue
    fi
    echo "[item] $i start $(date +%T)"
    "$PY" tableqa.py --dataset sstqa --start-index "$i" --end-index "$i" \
        --model-name-table2tree "$MODEL" --model-name-treeqa "$MODEL"; rc=$?
    echo "[item] $i exit $rc $(date +%T)"
    printf '%s\t%s\t%s\n' "$i" "$rc" "$(date +%T)" >> "$OUT/items.tsv"
  done
  echo '[items] loop finished'
) || exit $?

# Without a sandbox the records are in the clone's own record/ folder; with one, that folder IS
# <out>/records (mounted) and this copies nothing.
if [ ! "$AGENT_DIR/record" -ef "$OUT/records" ]; then
  for i in $IDS_SPACE; do cp -n "$AGENT_DIR"/record/batch_qa_results_sstqa_"${i}-${i}"_*.json "$OUT/records/" 2>/dev/null; done
fi

# The record audit: did every requested id produce a record? An id that ran and left no record is
# the shape patch 0003 prevents; read the log of that id before running it again.
MISSING=""
for i in $IDS_SPACE; do
  ls "$OUT"/records/batch_qa_results_sstqa_"${i}-${i}"_*.json >/dev/null 2>&1 || MISSING="$MISSING $i"
done
if [ -n "$MISSING" ]; then
  echo "[audit] ids with no record:$MISSING"
  exit 6
fi
echo "[audit] every requested id produced a record"

# ---- stage 2: the selector, on the small model -------------------------------------------------
# The selector appends to selection_rows.jsonl, so a second pass into the same folder would mix runs.
SEL=$OUT/select
if [ -s "$SEL/selection_calls.json" ]; then
  echo "[select] $SEL/selection_calls.json exists: the selector already ran"
  exit 0
fi
test ! -e "$SEL/selection_rows.jsonl" || { echo "[select] $SEL/selection_rows.jsonl exists without a summary (an interrupted pass); move it away and run again" >&2; exit 3; }
(
  export USER="${USER:-compare}" LOGNAME="${LOGNAME:-${USER:-compare}}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export TMPDIR="$SEL/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
  export ASTRA_DATASET_DIR="$OUT/inputs/dataset" ASTRA_SSTQA_SPLIT=$SPLIT
  export ASTRA_OMIT_TEMPERATURE=1 ASTRA_REASONING_EFFORT=medium ASTRA_TIMEOUT_MS=600000
  export ASTRA_CLONE="$AGENT_DIR"
  # The selector gets the client switches above and nothing of stage 1: no embedding model, no tree cache.
  unset ASTRA_EMBEDDING_MODEL_PATH ASTRA_CACHE_ROOT ASTRA_PREFLIGHT_FORBIDDEN ASTRA_MAX_TOKENS HF_HOME
  unset ASTRA_EMBEDDING_MODEL_NAME ASTRA_EMBEDDING_BASE_URL ASTRA_EMBEDDING_API_KEY
  mkdir -p "$SEL/tmp"
  cd "$AGENT_DIR" && "$PY" "$HERE/sstqa_zh_select.py" --records "$OUT/records" \
      --ids "$OUT/inputs/ids.json" --out "$SEL" --model "$SELECTOR_MODEL"
)
