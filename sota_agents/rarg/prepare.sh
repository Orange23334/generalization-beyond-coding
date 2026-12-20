#!/usr/bin/env bash
# RARG on BRIGHT: host-side preparation of one run.
#
#     prepare.sh --benchmark bright --ids <ids.json> --out <dir>
#
# Runs on the host, before the agent starts and outside any sandbox. It maps the instance ids to
# RARG's per-domain query ids, makes on the host the checks that need git, and writes
#   <out>/inputs/ids_by_domain.json     the queries to run, per domain
#   <out>/inputs/queries_nogold/        the four query files without gold fields
#   <out>/inputs/empty_git/             an empty directory that masks <clone>/.git
#   <out>/inputs/provenance_<domain>.json   clone HEAD and sha256 of the patched files and the wrapper
#   <out>/inputs/env.sh                 every setting run.sh needs, resolved
#   <out>/mounts.txt                    one bind mount per line (src:dst[:ro]) for the sidecar
#
# GOLD. The clone's data/bright/queries/<domain>.jsonl carry gold_ids, gold_answer and excluded_ids
# for all 423 queries, and they are tracked files, so the same rows can be recovered from .git. The
# agent's bash tool runs model-written shell strings. Both are masked in the sandbox: the queries
# folder by a gold-free view, .git by an empty directory. The corpus and the documents (no labels)
# stay visible: the corpus is the task. The benchmark's own gold is never mounted.
#
# Needs: AGENT_DIR (patched clone, with .venv inside it), HF_HOME (the cache that holds
# nvidia/llama-nv-embed-reasoning-3b), a GPU, and the variables of compare/env.sh.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

SLUG=""; IDS_FILE=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) SLUG=$2; shift 2;;
    --ids)       IDS_FILE=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "prepare.sh: unknown argument $1" >&2; exit 2;;
  esac
done
refuse() { echo "refusing: $1" >&2; exit "${2:-5}"; }
[ "$SLUG" = bright ] || refuse "this recipe runs the benchmark bright, not '$SLUG'" 2
[ -f "$IDS_FILE" ] || refuse "--ids $IDS_FILE is not a file" 2
[ -n "$OUT" ] || refuse "--out is required" 2
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)

RARG=${AGENT_DIR:?AGENT_DIR (the patched RARG clone) is required}
RARG=$(cd "$RARG" && pwd)
HF_HOME=${RARG_HF_HOME:-${HF_HOME:-$COMPARE_WORK/services/hf_cache}}
HFMODEL=$HF_HOME/hub/models--nvidia--llama-nv-embed-reasoning-3b
SNAPSHOT=4234447befe1cac7cf4e995da8fcf64307c60168
RUN_IMG=${RUN_IMAGE:-rarg-run:gpu-env}
MODEL=${RARG_MODEL:-$BACKBONE_MODEL}

# The usage meter of the run is started after this script, in the same environment. It records the
# request parameters before it removes the keys named in METER_STRIP_KEYS, so with that variable set
# the log could say "medium" for calls that were forwarded without an effort.
[ -z "${METER_STRIP_KEYS:-}" ] || refuse "METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it for this run" 2

# --- the environment: upstream's wrappers call <clone>/.venv/bin/python ---------------------------
test -x "$RARG/.venv/bin/python" || refuse "$RARG/.venv/bin/python missing. RARG's own wrapper scripts use the environment at <clone>/.venv; create it there or link it: ln -s \"\${AGENT_VENV}\" $RARG/.venv"

# --- instances: benchmark instance ids -> per-domain query ids -------------------------------------
mkdir -p "$OUT/inputs/queries_nogold" "$OUT/inputs/empty_git" "$OUT/hf_home" "$OUT/rarg_logs" \
  || refuse "could not create the run inputs" 3
python3 "$HERE/map_ids.py" "$IDS_FILE" "$RARG/data/bright/queries" "$OUT/inputs/ids_by_domain.json" \
  || refuse "the ids could not be mapped to per-domain query ids" 6
DOMAINS=$(python3 -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['domains']))" "$OUT/inputs/ids_by_domain.json")
python3 -c "import json,sys;print(','.join(str(i) for i in json.load(open(sys.argv[1]))['instance_ids']))" "$OUT/inputs/ids_by_domain.json" > "$OUT/inputs/ids.txt"

# --- provenance, on the host, because .git cannot be in the sandbox -------------------------------
# Exactly the three checks rarg_run.sh makes on a host, plus the wrapper's identity. The patch files
# carry a note before the diff, and the `index` line depends on the repository, so the comparison is
# on the diff body without that line.
patch_body() { sed -n '/^diff --git /,$p' "$1" | grep -v '^index '; }
git -C "$RARG" diff scripts/ts_mirror_agent/llm_client.py | grep -v '^index ' | cmp -s - <(patch_body "$HERE/patches/0001-responses-api-adapter.patch") \
  || refuse "llm_client.py is not exactly patches/0001"
git -C "$RARG" diff activate.sh | grep -v '^index ' | cmp -s - <(patch_body "$HERE/patches/0002-activate-local-ripgrep.patch") \
  || refuse "activate.sh is not exactly patches/0002"
other=$(git -C "$RARG" diff --name-only | grep -v -x -e scripts/ts_mirror_agent/llm_client.py -e activate.sh || true)
test -z "$other" || refuse "unexpected tracked changes in $RARG: $other"
test ! -d "$RARG/qr_head_discovery" \
  || refuse "$RARG/qr_head_discovery now exists; RARG+ may be reproducible and the choice of the RARG configuration should be revisited"
test -f "$HFMODEL/snapshots/$SNAPSHOT/config.json" \
  || refuse "the llama-nv-embed-reasoning-3b snapshot $SNAPSHOT is missing under $HFMODEL"
# upstream's own scripts create <clone>/logs on a host run; it must exist as a mountpoint, because a
# nested mountpoint cannot be created inside a read-only bind mount.
mkdir -p "$RARG/logs" || refuse "could not create $RARG/logs (needed as a mountpoint)" 3

for DOMAIN in $DOMAINS; do
  WRAPPER=$RARG/scripts/bright/run_ts_mirror_agent_${DOMAIN}_no_rerank_nemo_prompt.sh
  [ "$DOMAIN" = robotics ] && WRAPPER=$RARG/scripts/bright/run_ts_mirror_agent_robotics_no_rerank_nemo_prompt_rerun2.sh
  test -f "$WRAPPER" || refuse "wrapper missing: $WRAPPER"
  grep -qx 'PARAGRAPH_RERANK_MODEL="${PARAGRAPH_RERANK_MODEL:-none}"' "$WRAPPER" \
    && grep -qx 'RG_RERANK_MATCH="${RG_RERANK_MATCH:-0}"' "$WRAPPER" \
    || refuse "$WRAPPER is not the RARG (no-rerank) wrapper"
  # --- data this domain needs ---
  INDEX=$RARG/data/indices/bright_llama_nv_reasoning_3b/$DOMAIN
  CORPUS=$RARG/bright_corpus/$DOMAIN
  test -f "$INDEX/index.faiss" || refuse "no FAISS index for $DOMAIN ($INDEX); build it with build_indices.sh"
  test -d "$CORPUS" || refuse "no exported corpus for $DOMAIN ($CORPUS); build it with build_indices.sh"
  IDS=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]))['domains'][sys.argv[2]];print(','.join(d['query_ids'])+' '+','.join(str(i) for i in d['instance_ids']))" "$OUT/inputs/ids_by_domain.json" "$DOMAIN")
  python3 "$HERE/provenance.py" "$OUT/inputs/provenance_$DOMAIN.json" "$RARG" "$WRAPPER" "$RUN_IMG" "$DOMAIN" "${IDS%% *}" "${IDS##* }" \
    || refuse "the provenance record for $DOMAIN was not written"
done

# --- the gold-stripped queries view and the .git mask ----------------------------------------------
python3 "$HERE/strip_queries.py" "$RARG/data/bright/queries" "$OUT/inputs/queries_nogold" || refuse "the gold-stripped queries view was not written" 6
! grep -rlq -e gold_ids -e gold_answer -e excluded_ids "$OUT/inputs/queries_nogold" \
  || refuse "a gold field survived in the queries view" 6
test -z "$(ls -A "$OUT/inputs/empty_git")" || refuse "the .git mask is not empty" 6

cat > "$OUT/inputs/env.sh" <<ENVSH
# Generated by sota_agents/rarg/prepare.sh; sourced by run.sh.
export USER=$(id -un) LOGNAME=$(id -un) PYTHONUNBUFFERED=1
export AGENT_DIR=$RARG
export RECIPE_DIR=$HERE
export HF_HOME=$HF_HOME
export RARG_MODEL=$MODEL
ENVSH

# --- mounts, each one a hole in the isolation, so each one is here for a reason --------------------
#   <clone> ro                    agent code, environment, prompts, rg, corpus, FAISS index
#   queries_nogold -> queries ro  the same query rows with gold removed
#   empty_git -> .git ro          masks the object store, which holds the gold rows at HEAD
#   rarg_logs -> <clone>/logs     the model server's pid/log file; the clone itself stays read-only
#   the model directory ro        llama-nv-embed-reasoning-3b (blobs + snapshots: the snapshot is symlinks)
#   hf_home -> HF_HOME            a writable Hugging Face home holding nothing but that one model
#   the interpreter ro            the Python the clone's environment is built on, if outside the clone
#   run.sh, rarg_run.sh ro        two single files
#   <out> rw                      everything the run writes
#   <out>/inputs ro               re-mounted read-only over the run directory, so the agent cannot
#                                 rewrite its own queries view
PYHOME=$(dirname "$(dirname "$(readlink -f "$RARG/.venv/bin/python")")")
MOUNTS=(
  "$RARG:$RARG:ro"
  "$OUT/inputs/queries_nogold:$RARG/data/bright/queries:ro"
  "$OUT/inputs/empty_git:$RARG/.git:ro"
  "$OUT/rarg_logs:$RARG/logs"
  "$HFMODEL:$HFMODEL:ro"
  "$OUT/hf_home:$HF_HOME"
  "$HERE/run.sh:$HERE/run.sh:ro" "$HERE/rarg_run.sh:$HERE/rarg_run.sh:ro"
  "$OUT:$OUT"
  "$OUT/inputs:$OUT/inputs:ro"
)
case "$PYHOME/" in "$RARG/"*) ;; *) MOUNTS+=("$PYHOME:$PYHOME:ro");; esac
VENV_REAL=$(readlink -f "$RARG/.venv")
case "$VENV_REAL/" in "$RARG/"*) ;; *) MOUNTS+=("$VENV_REAL:$VENV_REAL:ro");; esac
GOLD="$COMPARE_REPO/benchmarks/$SLUG $COMPARE_WORK/datasets/$SLUG $COMPARE_WORK/instances/$SLUG $COMPARE_WORK/tasks/$SLUG"
for m in "${MOUNTS[@]}"; do
  src=${m%%:*}
  for g in $GOLD; do
    case "$g/" in "$src/"*) refuse "gold $g is inside mount source $src" 8;; esac
    case "$src/" in "$g/"*) refuse "mount source $src is inside gold $g" 8;; esac
  done
done
printf '%s\n' "${MOUNTS[@]}" > "$OUT/mounts.txt"
docker image inspect "$RUN_IMG" >/dev/null 2>&1 \
  || echo "  [note] run image $RUN_IMG is not present. The sandbox needs an image that exposes the GPU: docker build -t $RUN_IMG $HERE/image"
echo "  [prepared] $OUT: domains $DOMAINS; mount list in $OUT/mounts.txt"
