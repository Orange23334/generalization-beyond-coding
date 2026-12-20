#!/usr/bin/env bash
# CacheRAG on the knowledge-graph questions of CRAG (578 items in three splits: head, torso, tail).
#
#     run.sh --benchmark crag --ids <ids.json> --out <dir>
#
# Started by `python -m compare sota run cacherag crag --ids ...` inside the metered and proxied
# environment: OPENAI_BASE_URL points at the usage meter, OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY,
# NO_PROXY and PROBE_DIR are exported, AGENT_DIR is the patched clone and AGENT_VENV its Python
# environment. The agent runs on the host; it executes no model-written code (the model selects
# calls of the CRAG mock API from a fixed set).
#
# ORDER-DEPENDENT. The driver writes every successful plan back into its plan cache and later
# items retrieve from it, so each split runs sequentially from its first item, in one process, and
# is never resumed or split over workers. The id file must therefore name the whole set.
#
# Needs: a GPU for the Llama-3.1-8B-Instruct router, the CRAG mock API serving on CRAG_SERVER, and
# the data of the upstream archive unpacked in the clone (NOTES.md).
#
# Optional variables (exported by the caller, or passed with `run --env NAME=VALUE`): CRAG_SPLITS (default head,torso,tail), CRAG_LIMIT (N > 0 runs the first N items
# of each split as a smoke test; the id file is then not checked), CRAG_LLM_MODEL (default
# $BACKBONE_MODEL), CRAG_ROUTER_MODEL_DIR, CRAG_SERVER (default http://127.0.0.1:8000),
# CRAG_RATE_LIMIT_RETRIES (default 10), CRAG_REASONING_EFFORT (default medium, sent on every call by
# patch 0003; unset or empty means medium), CRAG_SKIP_DONE=1 (resume; changes the result, see NOTES.md).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

BENCH=""; IDS_FILE=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2 ;;
    --ids) IDS_FILE=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    *) echo "usage: run.sh --benchmark crag --ids <ids.json> --out <dir>"; exit 2 ;;
  esac
done
[ "$BENCH" = crag ] || { echo "refusing: CacheRAG runs on crag, not '$BENCH'"; exit 2; }
[ -n "$OUT" ] || { echo "refusing: --out is required"; exit 2; }

export AGENT_DIR="${AGENT_DIR:-$COMPARE_AGENTS_DIR/cacherag}"
export AGENT_VENV="${AGENT_VENV:-$AGENT_DIR/.venv}"
export CRAG_SERVER="${CRAG_SERVER:-http://127.0.0.1:8000}"
export HF_HOME="${HF_HOME:-$COMPARE_WORK/services/hf_cache}"
# Every agent of the comparison sends reasoning effort medium explicitly; patch 0003 sends this value.
export CRAG_REASONING_EFFORT="${CRAG_REASONING_EFFORT:-medium}"
CLONE=$AGENT_DIR
MODEL=${CRAG_LLM_MODEL:-$BACKBONE_MODEL}
SPLITS=${CRAG_SPLITS:-head,torso,tail}
LIMIT=${CRAG_LIMIT:-0}

# --- refusals: nothing below this block calls the model --------------------------------------------
test -d "$CLONE/scripts" || { echo "refusing: no CacheRAG clone at $CLONE (python -m compare sota setup cacherag)"; exit 2; }
test -x "$AGENT_VENV/bin/python" || { echo "refusing: no interpreter at $AGENT_VENV/bin/python"; exit 5; }
for f in data/crag-htt-updated/head-test.jsonl data/crag-htt-updated/torso-test.jsonl \
         data/crag-htt-updated/tail-test.jsonl results/time_extracted.json results/kg_preprocessed.json \
         auto-gen-cache/updated_example_cache_content_crag.pkl auto-gen-cache/updated_example_cache_crag.pkl \
         mockapi/crag-mock-api/apiwrapper/pycragapi.py mockapi/crag-mock-api/cragkg/finance/company_name.dict; do
  test -e "$CLONE/$f" || { echo "refusing: $CLONE/$f is missing (NOTES.md, data to prepare)"; exit 2; }
done

if [ "$LIMIT" -gt 0 ]; then
  echo "smoke run: the first $LIMIT item(s) of each split in '$SPLITS'; the id file is not used"
else
  [ -f "$IDS_FILE" ] || { echo "refusing: no id file at '$IDS_FILE'"; exit 2; }
  [ "$SPLITS" = "head,torso,tail" ] || echo "note: CRAG_SPLITS=$SPLITS runs part of the set"
  N=$(python3 "$HERE/check_full_set.py" "$IDS_FILE" "$CLONE") || { echo "refusing: see above"; exit 2; }
  echo "id file names the whole set ($N items)"
fi

# No resume by default: a split continued after a stop starts from the shipped plan cache again,
# without the plans its earlier items had written, and its remaining answers change.
if ls "$OUT"/full-backup-*.jsonl >/dev/null 2>&1 && [ "${CRAG_SKIP_DONE:-}" != 1 ]; then
  echo "refusing: $OUT already holds answer files. Use a new --out, or set CRAG_SKIP_DONE=1 to"
  echo "          resume knowingly (the resumed split then starts from a cold plan cache)."
  exit 3
fi

# The mock API must be serving before the driver starts; it is local and is not proxied.
python3 "$HERE/check_mock_api.py" "$CRAG_SERVER" 2>/dev/null \
  || { echo "refusing: the CRAG mock API does not answer on $CRAG_SERVER (NOTES.md, services)"; exit 2; }

if [ -z "${CRAG_ROUTER_MODEL_DIR:-}" ] && ! ls -d "$HF_HOME"/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/* >/dev/null 2>&1; then
  echo "note: no local snapshot of unsloth/Llama-3.1-8B-Instruct under $HF_HOME and CRAG_ROUTER_MODEL_DIR"
  echo "      is unset; the driver will try to download the router, which a closed egress policy refuses."
fi

# --- the run ---------------------------------------------------------------------------------------
# cacherag_run.py sets CRAG_OMIT_TEMPERATURE=1 (the backbone accepts only its default temperature),
# keeps NO_PROXY for the local mock API, and starts upstream's driver from scripts/ with the clone's
# interpreter. Its log is <out>/run.log.
python3 "$HERE/cacherag_run.py" --out "$OUT" --splits "$SPLITS" --limit "$LIMIT" --model "$MODEL"
