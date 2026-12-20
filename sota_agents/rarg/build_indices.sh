#!/usr/bin/env bash
# RARG on BRIGHT: export the corpus of each domain and build its FAISS index with RARG's own scripts.
#
#     build_indices.sh                       # all four domains
#     DOMAINS="economics" build_indices.sh   # some of them
#
# RARG's release does not include the retrieval index. For each domain this runs, from the clone,
#   dci-export-bright-docs   parquet documents -> a directory of text files that ripgrep can search
#   scripts/build_embedding_index.py   every document through nvidia/llama-nv-embed-reasoning-3b
#   bright_index_sanity.py   an index of zero vectors builds, searches and scores without complaint
# and moves an index that fails the sanity check aside so nothing can load it. One GPU, batch size 8,
# no tensor parallelism (the authors' script defaults to two GPUs and batch size 1); about 65
# documents per second on one A100, 290,789 documents in all.
#
# Needs: AGENT_DIR (the clone, with its environment at .venv), HF_HOME with the embedding model
# already downloaded, and the documents parquet files in <clone>/data/bright/docs. No model endpoint.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"
RARG=${AGENT_DIR:?AGENT_DIR (the RARG clone) is required}
PY=$RARG/.venv/bin/python
HF_HOME=${RARG_HF_HOME:-${HF_HOME:-$COMPARE_WORK/services/hf_cache}}
FRACTION=${FRACTION:-0.19}; BATCH=${BATCH:-8}; MIN_FREE_MIB=${MIN_FREE_MIB:-16000}
L=${BUILD_LOG_DIR:-$COMPARE_WORK/services/rarg_index_build}
test ! -e "$L" || { echo "refusing: $L exists; set BUILD_LOG_DIR to a new folder"; exit 3; }
DOMAINS=${DOMAINS:-biology earth_science economics robotics}
declare -A EXPECT=([biology]=57359 [earth_science]=121249 [economics]=50220 [robotics]=61961)
# The benchmark's pinned copy of the documents, if it is there: the index must be built from the same files.
SPEC_CACHE=${BRIGHT_SOURCE_CACHE:-$COMPARE_WORK/datasets/bright}
for d in $DOMAINS; do
  test -n "${EXPECT[$d]:-}" || { echo "refusing: unknown domain $d"; exit 3; }
  test ! -e "$RARG/data/indices/bright_llama_nv_reasoning_3b/$d" || { echo "refusing: index dir for $d exists"; exit 3; }
  if [ -f "$SPEC_CACHE/documents_$d.parquet" ]; then
    cmp -s "$RARG/data/bright/docs/$d-00000-of-00001.parquet" "$SPEC_CACHE/documents_$d.parquet" \
      || { echo "refusing: $d documents parquet differs from the benchmark's pinned copy"; exit 3; }
  fi
done
[ -f "$HF_HOME/hub/models--nvidia--llama-nv-embed-reasoning-3b/refs/main" ] || { echo "refusing: embedding model not in $HF_HOME"; exit 3; }
mkdir -p "$L/tmp" "$L/cache"
export CUDA_VISIBLE_DEVICES=0 EMBED_DEVICE=cuda:0 HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$L/tmp" XDG_CACHE_HOME="$L/cache" TRITON_CACHE_DIR="$L/cache/triton" TOKENIZERS_PARALLELISM=false
unset HTTPS_PROXY HTTP_PROXY https_proxy http_proxy
BPID=""
on_signal() { if [ -n "$BPID" ] && kill -0 "$BPID" 2>/dev/null; then kill -TERM "$BPID"; fi; exit 143; }
trap on_signal TERM INT HUP
for d in $DOMAINS; do
  corpus=$RARG/bright_corpus/$d
  out=$RARG/data/indices/bright_llama_nv_reasoning_3b/$d
  echo "[$(date +%T)] $d: export"
  if [ -e "$corpus" ]; then
    echo "  corpus dir exists; verifying its count"
  else
    (cd "$RARG" && "$RARG/.venv/bin/dci-export-bright-docs" --source-root data/bright/docs --output-root bright_corpus --subset "$d") \
      > "$L/export_$d.log" 2>&1 || { echo "  export failed; see $L/export_$d.log"; exit 4; }
  fi
  n=$(find "$corpus" -type f \( -name '*.txt' -o -name '*.html' -o -name '*.md' \) | wc -l)
  [ "$n" = "${EXPECT[$d]}" ] || { echo "  corpus has $n docs, expected ${EXPECT[$d]}"; exit 4; }
  free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [ "$free" -ge "$MIN_FREE_MIB" ] || { echo "  GPU 0 has $free MiB free < $MIN_FREE_MIB; stopping before $d"; exit 4; }
  echo "[$(date +%T)] $d: build $n docs, batch $BATCH, TP 1, memory fraction $FRACTION"
  t0=$(date +%s)
  "$PY" -u -c 'import runpy, sys, torch
torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]), 0)
script = sys.argv[2]; sys.argv = sys.argv[2:]
runpy.run_path(script, run_name="__main__")' "$FRACTION" "$RARG/scripts/build_embedding_index.py" \
    --corpus-dir "$corpus" --output-dir "$out" --model nvidia/llama-nv-embed-reasoning-3b \
    --model-type llama_nv_embed_reasoning_3b --backend transformers --batch-size "$BATCH" --max-model-len 8192 \
    --tensor-parallel-size 1 --gpu-memory-utilization "$FRACTION" --device cuda:0 > "$L/build_$d.log" 2>&1 &
  BPID=$!
  echo "$BPID" > "$L/build_$d.pid"
  wait "$BPID"; rc=$?; BPID=""
  echo "  build exit $rc after $(( $(date +%s) - t0 )) s"
  [ "$rc" = 0 ] || { echo "  build failed; last lines:"; tail -5 "$L/build_$d.log"; exit 4; }
  if "$PY" "$HERE/bright_index_sanity.py" --index-dir "$out" --corpus-dir "$corpus" \
       --expected-docs "${EXPECT[$d]}" > "$L/sanity_$d.json" 2>&1; then
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('  sanity pass', json.dumps(d['sample']), json.dumps(d['full_scan']))" "$L/sanity_$d.json"
  else
    mv "$out" "$out.FAILED_SANITY_$(date +%Y%m%d_%H%M%S)"
    echo "  SANITY FAILED for $d; index moved aside so nothing can load it (see $L/sanity_$d.json)"; exit 5
  fi
done
echo "[$(date +%T)] done"
