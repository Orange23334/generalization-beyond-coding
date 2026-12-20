#!/usr/bin/env bash
# EnSI-RAG on OOLONG: build the offline slice that run.sh reads. No model call; downloads the
# OOLONG test split from the Hugging Face Hub (network), about 300 MB of output.
#
#     prepare_slice.sh [<slice dir>]        default: $COMPARE_WORK/datasets/oolong/ensi_slice
#
# It runs upstream's step 0 (00_download_oolong_synth.py) once for the first 192 queries of the
# test split at context length 262144, the evaluation scope of the benchmark. The result,
# <slice dir>/selected_queries.jsonl, is the file upstream's `dataset.local_jsonl` branch reads:
# row i carries selected_query_index i, so `--start i --limit 1` selects the same query offline
# as over the stream. Needs AGENT_DIR (the clone that `python -m compare sota setup ensi_rag` made,
# $COMPARE_AGENTS_DIR/ensi_rag by default) and AGENT_VENV (its Python environment).
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"
: "${AGENT_DIR:?AGENT_DIR (the clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
DIR=${1:-$COMPARE_WORK/datasets/oolong/ensi_slice}
E=$AGENT_DIR/ensi-rag-oolong-eval
PY="$AGENT_VENV/bin/python"
test ! -e "$DIR/selected_queries.jsonl" || { echo "refusing: $DIR/selected_queries.jsonl exists"; exit 3; }
mkdir -p "$DIR"; DIR=$(cd "$DIR" && pwd)
# Step 0 makes no model call; the endpoint and the model names in this config are never used.
"$PY" "$HERE/make_config.py" --upstream "$E/configs/oolong_openai.yaml" --out "$DIR/slice_config.yaml" \
      --base-url "http://127.0.0.1:1/unused" --work-dir "$DIR" --output-root "$DIR" \
      --backbone "$BACKBONE_MODEL" --small "$SMALL_MODEL" --start 0 --limit 192
( cd "$E" && "$PY" 00_download_oolong_synth.py --config "$DIR/slice_config.yaml" --start 0 --limit 192 )
test -f "$DIR/selected_queries.jsonl" || { echo "step 0 wrote no selected_queries.jsonl"; exit 4; }
echo "slice: $DIR/selected_queries.jsonl  rows: $(wc -l < "$DIR/selected_queries.jsonl")  sha256: $(sha256sum "$DIR/selected_queries.jsonl" | cut -d' ' -f1)"
