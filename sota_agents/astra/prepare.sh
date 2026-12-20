#!/usr/bin/env bash
# ASTRA on SSTQA (Chinese split): the host-side preparation of a run. No model call, no network.
#
#   prepare.sh --benchmark sstqa_zh --ids <ids.json> --out <dir>
#
# It runs on the host BEFORE the agent is started in the sandbox, because it reads the dataset with
# its labels and the agent must not. It writes under <dir>:
#   inputs/ids.json              {"ids": [...]}, the requested instance ids (row indices of test.jsonl)
#   inputs/dataset/SSTQA-zh/     test.jsonl with every label blanked; table/ is a mount point
#   inputs/gold_check.json       proof that no label survived
#   inputs/empty_dataset/        an empty folder mounted over the clone's own dataset/ (which has labels)
#   run.env                      the settings run.sh reads (the sandbox forwards no other variables)
#   mounts.txt                   the mounts the sandbox needs, one SRC:DST[:ro] per line
#   records/  tree_cache/  tmp/  tiktoken_cache/
#
# Variables: AGENT_DIR (the patched clone), AGENT_VENV (its Python environment), COMPARE_WORK,
#   SSTQA_SOURCE_ROOT the split with labels: test.jsonl + table/*.xlsx, the folder the benchmark's
#                     generator reads (default $COMPARE_WORK/datasets/sstqa_zh; the split ships in
#                     the agent's repository under dataset/SSTQA-zh)
#   HF_HOME           Hugging Face cache root (default $COMPARE_WORK/services/hf)
#   ASTRA_E5_PATH     the sentence-transformers snapshot of intfloat/multilingual-e5-large
#                     (default: revision 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3 under $HF_HOME/hub)
#   ASTRA_TIKTOKEN_CACHE   optional folder holding the cl100k_base blob of tiktoken
#                     (default $COMPARE_WORK/services/tiktoken_cache)
# ASTRA_EMBEDDING_MODEL_NAME, ASTRA_EMBEDDING_BASE_URL, ASTRA_EMBEDDING_API_KEY and METER_STRIP_KEYS
# must not be set.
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
say()    { echo "[astra] $*"; }
[ "$BENCH" = sstqa_zh ] || refuse "this recipe runs the benchmark sstqa_zh, not '$BENCH'" 2
[ -f "$IDS" ] || refuse "no ids file at '$IDS'" 2
[ -n "$OUT" ] || refuse "--out is required" 2
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)

# The usage meter of the run is started after this script, in the same environment. A strip list
# (METER_STRIP_KEYS) would remove request keys, reasoning_effort among them, before the call is
# forwarded, while the usage log still shows the request as the agent sent it.
[ -z "${METER_STRIP_KEYS:-}" ] || refuse "METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it, the run sends its requests unchanged"

AGENT_DIR=${AGENT_DIR:-$COMPARE_AGENTS_DIR/astra}
AGENT_VENV=${AGENT_VENV:-$AGENT_DIR/.venv}
SPLIT=SSTQA-zh
SOURCE=${SSTQA_SOURCE_ROOT:-$COMPARE_WORK/datasets/sstqa_zh}
SOURCE_SHA=9b0dd99aa77a71c4fcc93eca58d1b5bdb1eb7cb9e16745abfcdd83290c03dd63   # test.jsonl of SSTQA-zh at the pinned commit
HF_ROOT=${HF_HOME:-$COMPARE_WORK/services/hf}
E5_TREE=$HF_ROOT/hub/models--intfloat--multilingual-e5-large
E5=${ASTRA_E5_PATH:-$E5_TREE/snapshots/3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3}
TK_STAGE=${ASTRA_TIKTOKEN_CACHE:-$COMPARE_WORK/services/tiktoken_cache}
TK_CL100K=9b5ad71b2ce5302211f9c61530b329a4922fc6a4      # tiktoken's cache file name of cl100k_base

# The embedding is Multilingual-E5-Large, set by ASTRA_EMBEDDING_MODEL_PATH and nothing else.
# treeqa.py has `self.embedding_api_mode = bool(embedding_model_name)` and patch 0001 fills that
# argument from ASTRA_EMBEDDING_MODEL_NAME, so setting that name, even to a harmless looking value,
# reroutes path retrieval from the local model to an OpenAI-compatible embedding endpoint, silently.
# `${v+x}` is "set at all": a variable that is present is a variable someone meant to use.
for v in ASTRA_EMBEDDING_MODEL_NAME ASTRA_EMBEDDING_BASE_URL ASTRA_EMBEDDING_API_KEY; do
  [ -z "${!v+x}" ] || refuse "$v is set in this environment. The embedding is set only by ASTRA_EMBEDDING_MODEL_PATH; unset $v and run again."
done

# the material this run needs, each one a refusal here rather than a surprise inside the sandbox
test -f "$AGENT_DIR/tableqa.py" -a -f "$AGENT_DIR/treeqa.py" -a -f "$AGENT_DIR/llm_select.py" || refuse "$AGENT_DIR is not an ASTRA checkout" 2
test -x "$AGENT_VENV/bin/python" || refuse "$AGENT_VENV/bin/python is missing (scoring needs it too)"
PYHOME=$(sed -n 's/^home *= *//p' "$AGENT_VENV/pyvenv.cfg" 2>/dev/null | head -1)
test -d "$PYHOME" || refuse "the interpreter home named in $AGENT_VENV/pyvenv.cfg is missing"
PYHOME=$(dirname "$PYHOME")

# the Chinese split, by content
test -d "$SOURCE/table" -a -f "$SOURCE/test.jsonl" || refuse "the SSTQA-zh source $SOURCE is not there (test.jsonl + table/)" 2
GOT_SHA=$(sha256sum "$SOURCE/test.jsonl" | cut -d' ' -f1)
test "$GOT_SHA" = "$SOURCE_SHA" || refuse "$SOURCE/test.jsonl is sha256 $GOT_SHA, not the $SOURCE_SHA of the pinned release" 6
N_XLSX=$(ls "$SOURCE/table"/*.xlsx 2>/dev/null | wc -l)
test "$N_XLSX" = 102 || refuse "$SOURCE/table holds $N_XLSX workbooks, expected 102" 6
say "source $SOURCE: test.jsonl sha256 ${GOT_SHA:0:16}..., $N_XLSX workbooks"

# the embedding snapshot, on disk, by file
test -d "$E5" || refuse "the Multilingual-E5-Large snapshot is not at $E5"
for f in config.json model.safetensors tokenizer.json sentence_bert_config.json modules.json; do
  test -f "$E5/$f" || refuse "$E5/$f is missing; this is not a loadable sentence-transformers snapshot"
done
E5_DIM=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('hidden_size'))" "$E5/config.json" 2>/dev/null || echo "?")
test "$E5_DIM" = 1024 || refuse "$E5/config.json reports hidden_size=$E5_DIM, not the 1024 of Multilingual-E5-Large"
case "$E5" in *multilingual-e5-large*) ;; *) refuse "ASTRA_E5_PATH=$E5 is not a multilingual-e5-large snapshot";; esac
case "$E5" in "$E5_TREE"/*) E5_MOUNT=$E5_TREE;; *) E5_MOUNT=$E5;; esac
say "embedding: $E5 (hidden_size $E5_DIM)"

# the ids: a JSON list, or an object with the key "ids"
mkdir -p "$OUT/inputs/empty_dataset" "$OUT/records" "$OUT/tree_cache" "$OUT/tmp" "$OUT/tiktoken_cache" "$OUT/select"
python3 -c "
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
ids = [int(x) for x in (d['ids'] if isinstance(d, dict) else d)]
assert ids and all(0 <= i < 764 for i in ids), 'ids must be row indices of test.jsonl (0..763)'
json.dump({'ids': ids}, open(sys.argv[2], 'w', encoding='utf-8'))
print('[astra] %d ids' % len(ids))" "$IDS" "$OUT/inputs/ids.json" || refuse "could not read the ids from $IDS" 6

# the dataset without labels that the agent is given, made on the host and proven here
python3 "$HERE/sanitise_dataset.py" "$SOURCE" "$OUT/inputs/dataset/$SPLIT" "$OUT/inputs/gold_check.json" \
  || refuse "the dataset without labels was not written" 6

# The tokenizer, resolved on the host. ASTRA counts tokens with tiktoken for every table; on a cache
# miss tiktoken fetches the encoding from the network, which the sandbox does not admit. ASTRA
# catches the failure and falls back to a character estimate, so this is token bookkeeping and not
# the run, but an unresolved tokenizer puts denied lines into the egress log.
if [ -f "$TK_STAGE/$TK_CL100K" ]; then
  cp -n "$TK_STAGE/$TK_CL100K" "$OUT/tiktoken_cache/" 2>/dev/null || true
  say "tiktoken cl100k_base staged from $TK_STAGE"
else
  say "no cl100k_base blob at $TK_STAGE: ASTRA's token accounting will fall back to its character estimate"
fi

# The sandbox forwards the endpoint and proxy variables only, so everything else run.sh needs is written here.
for kv in "AGENT_DIR=$AGENT_DIR" "AGENT_VENV=$AGENT_VENV" "BACKBONE_MODEL=$BACKBONE_MODEL" "SMALL_MODEL=$SMALL_MODEL" \
          "ASTRA_EMBEDDING_MODEL_PATH=$E5" "HF_HOME=$HF_ROOT" \
          "ASTRA_PREFLIGHT_FORBIDDEN=$SOURCE/test.jsonl:$AGENT_DIR/dataset/$SPLIT/test.jsonl"; do
  printf '%s=%q\n' "${kv%%=*}" "${kv#*=}"
done > "$OUT/run.env"

# The mounts of the sandbox. The clone is read-only; its record/ folder is not configurable, so
# the run's records folder is mounted over it; its own dataset/ carries the labels of every split
# and is covered by an empty folder (nothing reads it: ASTRA_DATASET_DIR points at the copy
# without labels). The dataset source itself is not mounted, only its workbooks.
{
  echo "$AGENT_DIR:$AGENT_DIR:ro"
  case "$AGENT_VENV" in "$AGENT_DIR"/*) ;; *) echo "$AGENT_VENV:$AGENT_VENV:ro";; esac
  echo "$PYHOME:$PYHOME:ro"
  # the interpreter home may be an alias (a symlink) of the versioned folder: mount that one too
  [ "$(readlink -f "$PYHOME")" = "$PYHOME" ] || echo "$(readlink -f "$PYHOME"):$(readlink -f "$PYHOME"):ro"
  echo "$OUT/records:$AGENT_DIR/record"
  echo "$E5_MOUNT:$E5_MOUNT:ro"
  echo "$SOURCE/table:$OUT/inputs/dataset/$SPLIT/table:ro"
  echo "$OUT:$OUT"
  echo "$OUT/inputs/empty_dataset:$AGENT_DIR/dataset:ro"
  echo "$HERE:$HERE:ro"
  echo "$COMPARE_REPO/compare:$COMPARE_REPO/compare:ro"
} > "$OUT/mounts.txt"
date -u +%FT%TZ > "$OUT/.prepared"
say "prepared $OUT (mounts in mounts.txt)"
