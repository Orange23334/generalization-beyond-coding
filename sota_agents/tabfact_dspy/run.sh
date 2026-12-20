#!/usr/bin/env bash
# CoT + MIPROv2 (DSPy, tabfact-prompt-optimization): the agent-specific part of one SciTab run.
#
#     run.sh --benchmark scitab --ids <ids.json> --out <run folder>
#
# Started by `python -m compare sota run tabfact_dspy scitab --ids ...` on the host side of the
# metered and proxied environment (compare/metering/probe.sh), which provides OPENAI_BASE_URL (the
# usage meter), OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY, PROBE_DIR, AGENT_DIR (the patched
# clone), AGENT_VENV (its Python environment) and the variables of compare/env.sh.
#
# What runs: upstream scripts/eval.py --module cot with the MIPROv2-optimized program
# (--load_path), on the CLEANED rows of the selected instances, inside Harbor's egress-control
# sidecar (sandbox: sidecar; run.sh enters it itself).
#
# The optimized program. Upstream releases the optimizer, not the instruction it produced for its
# own backbone, so the instruction is re-fitted with the released optimizer on the backbone of the
# comparison (build_program.sh, a model step). program/optimised_program.json in this folder is
# the program the paper evaluates (fitted on gpt-5.6-sol). TABFACT_PROGRAM_DIR names another
# build; on another backbone the instruction must be rebuilt.
#
# Mounts: four, and the clone is mounted by subdirectory.
#   1. $AGENT_DIR/scripts  :ro  eval.py, utils.py, model_config.py: the code under test
#   2. $AGENT_VENV         :ro  its interpreter and site-packages
#   3. the CPython install the environment's interpreter links to  :ro
#   4. <out>               :rw  inputs, results, and the run's own DSPy cache
# $AGENT_DIR/data is NOT mounted, so the labels of all other rows and both hybrid optimization sets
# stay outside; the command refuses from inside if they reappear. The subset still carries its own
# labels, because utils.load_examples builds `answer` from `label` and eval.py's metric needs it;
# the model never sees them (inputs are claim, table and caption only) and --module cot runs no
# model-written code.
set -u
unset METER_STRIP_KEYS   # the meter must log reasoning_effort exactly as it was sent

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

SLUG=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) SLUG=$2; shift 2;;
    --ids)       IDS=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$SLUG" = scitab ] && [ -n "$IDS" ] && [ -n "$OUT" ] || { echo "usage: run.sh --benchmark scitab --ids <ids.json> --out <run folder>" >&2; exit 2; }
: "${AGENT_DIR:?AGENT_DIR (the patched clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
: "${OPENAI_BASE_URL:?OPENAI_BASE_URL is not set: run.sh must be started inside the metered environment}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
: "${HTTPS_PROXY:?HTTPS_PROXY is not set}"
[ "${HARBOR_SANDBOX:-0}" != 1 ] || { echo "refusing: run.sh enters the sidecar itself; start it on the host side of the metered environment"; exit 5; }

THREADS=${TABFACT_THREADS:-4}
PY="$AGENT_VENV/bin/python"
SANDBOX="${COMPARE_SANDBOX:-$COMPARE_REPO/compare/metering/harbor_sandbox.sh}"
PROGRAM_DIR=${TABFACT_PROGRAM_DIR:-$HERE/program}
OVERLAP=$HERE/scitab_overlap_ids.json
PAPER_SPLIT=$COMPARE_REPO/benchmarks/scitab/paper_test_split_429.json
# The benchmark's raw file (SciTab dataset/sci_tab.json, 1,224 rows): the scorer's gold, host only.
GOLD=${SCITAB_GOLD:-$COMPARE_WORK/datasets/scitab/sci_tab.json}
TEST=$AGENT_DIR/data/scitab/scitab_test.json
for p in "$PY" "$IDS" "$AGENT_DIR/scripts/eval.py" "$TEST" "$AGENT_DIR/data/hybrid/hybrid_train.json" \
         "$GOLD" "$OVERLAP" "$PAPER_SPLIT" "$PROGRAM_DIR/optimised_program.json" "$SANDBOX"; do
  test -e "$p" || { echo "refusing: missing $p"; exit 5; }
done
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
for f in "$OUT/inputs" "$OUT/results" "$OUT/dspy_cache"; do
  test ! -e "$f" || { echo "refusing: $f exists (a fresh run folder and a fresh DSPy cache are required; use a new --out)"; exit 3; }
done

# The cleaner must still reproduce upstream's shipped cleaned rows (320/320 fields), or the inputs
# built below are not the agent's pipeline. No model call, about one second.
AGENT_DIR="$AGENT_DIR" python3 -B "$HERE/scitab_clean.py" --self-test >/dev/null 2>&1 \
  || { echo "refusing: scitab_clean.py --self-test failed; the cleaner no longer reproduces upstream's data/hybrid rows"; exit 5; }
# The paper's 429-row test portion must be disjoint from the 80 instances the optimizer saw.
python3 "$HERE/check_paper_split.py" "$PAPER_SPLIT" "$OVERLAP" \
  || { echo "refusing: paper_test_split_429.json is not the recorded 429 or overlaps the 80 optimization instances"; exit 5; }
# The behaviour the patch stack exists to guarantee: the effort is ALWAYS sent, empty means medium.
grep -q '^            reasoning_effort=_effort,$' "$AGENT_DIR/scripts/utils.py" \
  || { echo "refusing: scripts/utils.py does not send reasoning_effort unconditionally (is the patch series applied?)"; exit 5; }
grep -q 'TABFACT_LM_REASONING_EFFORT", "medium").strip() or "medium"' "$AGENT_DIR/scripts/utils.py" \
  || { echo "refusing: empty TABFACT_LM_REASONING_EFFORT does not fall back to medium"; exit 5; }
# The 80 instances shared with the optimizer's data, recomputed from the data files.
python3 "$HERE/check_overlap.py" "$OVERLAP" "$TEST" "$AGENT_DIR/data/hybrid/hybrid_train.json" \
        "$AGENT_DIR/data/hybrid/hybrid_dev.json" "$GOLD" \
  || { echo "refusing: the recorded 80 overlapping instances do not match the data"; exit 9; }

mkdir -p "$OUT/inputs"
cp "$IDS" "$OUT/ids.json"
# The k-row input: raw identity against the benchmark's file first, then the cleaning step.
python3 -B "$HERE/prepare_scitab.py" "$IDS" "$TEST" "$GOLD" "$OVERLAP" \
        "$OUT/inputs/subset.json" "$OUT/inputs/rows.json" "$HERE/scitab_clean.py" "$PAPER_SPLIT" \
  || { echo "refusing: the k-row input was not built"; exit 9; }

# The optimized program is COPIED into the run folder, so nothing but this run is inside the
# container, and so models_dir can be the copy's root, which makes
# utils.get_middle_path_from_load_path return `<model>/cot/miprov2_hybrid` instead of ".../unknown".
MODELS=$OUT/inputs/models/$BACKBONE_MODEL/cot/miprov2_hybrid
mkdir -p "$MODELS"
cp "$PROGRAM_DIR/optimised_program.json" "$MODELS/" || { echo "refusing: could not copy the optimized program into the run folder"; exit 9; }
for f in metadata.json hyperparameters.json; do test ! -f "$PROGRAM_DIR/$f" || cp "$PROGRAM_DIR/$f" "$MODELS/"; done
cmp -s "$PROGRAM_DIR/optimised_program.json" "$MODELS/optimised_program.json" \
  || { echo "refusing: the copied program differs from the build's"; exit 9; }

"$PY" "$HERE/eval_config.py" "$AGENT_DIR" "$OUT" "$THREADS" "$OUT/inputs/eval_config.yaml" \
  || { echo "refusing: eval config not written"; exit 9; }

# The agent command. Every check runs before the first billable call.
CMD='set -u
test -n "${OPENAI_API_KEY:-}" || { echo "refusing: OPENAI_API_KEY is empty inside the container"; exit 3; }
test -f "$PROBE_DIR/inputs/subset.json" || { echo "refusing: the k-row subset is not visible inside the container"; exit 3; }
test -f "$PROBE_DIR/inputs/eval_config.yaml" || { echo "refusing: the eval config is not visible inside the container"; exit 3; }
test -f "$PROBE_DIR/inputs/models/'"$BACKBONE_MODEL"'/cot/miprov2_hybrid/optimised_program.json" || { echo "refusing: the optimized program is not visible inside the container"; exit 3; }
if test -e "'"$AGENT_DIR/data"'"; then echo "refusing: '"$AGENT_DIR/data"' is visible inside the container - the labels of the other rows and both hybrid sets are in reach"; exit 4; fi
if test -e "'"$GOLD"'"; then echo "refusing: the benchmark gold '"$GOLD"' is visible inside the container"; exit 4; fi
if test -e "$PROBE_DIR/dspy_cache"; then echo "refusing: $PROBE_DIR/dspy_cache exists (a fresh per-run DSPy cache is required, or a replay would understate the cost)"; exit 3; fi
export USER=agent LOGNAME=agent PYTHONUNBUFFERED=1
export DSPY_CACHEDIR="$PROBE_DIR/dspy_cache" LITELLM_LOCAL_MODEL_COST_MAP=True
export TABFACT_LM_BASE_URL="$OPENAI_BASE_URL" TABFACT_LM_API_KEY="$OPENAI_API_KEY" TABFACT_LM_MODEL='"$BACKBONE_MODEL"'
# The effort is always sent, and unset or empty both mean medium. Patch 0005 sends the same
# "medium" if this line were deleted; it is here for the record.
export TABFACT_LM_REASONING_EFFORT=medium TABFACT_LM_MAX_TOKENS=16000
cd "'"$AGENT_DIR"'/scripts" || { echo "refusing: the scripts folder of the clone is not reachable inside the container"; exit 5; }
"'"$PY"'" eval.py --config "$PROBE_DIR/inputs/eval_config.yaml" --module cot \
  --model_name '"$BACKBONE_MODEL"' --dataset scitab --split test --tracking none \
  --num_threads '"$THREADS"' \
  --load_path "$PROBE_DIR/inputs/models/'"$BACKBONE_MODEL"'/cot/miprov2_hybrid/optimised_program.json" \
  --save_path "$PROBE_DIR/results"'

# Enter the sidecar: the allowlist holds exactly this run's meter and proxy, as IP:PORT; NO_PROXY
# names the bridge address so that the meter request does not go to the egress proxy.
to_bridge() { printf '%s' "${1/127.0.0.1/$DOCKER_BRIDGE_IP}" | sed "s#//localhost#//$DOCKER_BRIDGE_IP#"; }
hostport() { printf '%s' "$1" | sed -E 's#^[a-z]+://##; s#/.*$##'; }
S_BASE=$(to_bridge "$OPENAI_BASE_URL"); S_PROXY=$(to_bridge "$HTTPS_PROXY")
BASEPY=$("$PY" -c 'import sys; print(sys.base_prefix)') || exit 5
OPENAI_BASE_URL="$S_BASE" HTTPS_PROXY="$S_PROXY" HTTP_PROXY="$S_PROXY" \
NO_PROXY="localhost,127.0.0.1,$DOCKER_BRIDGE_IP" PROBE_DIR="$OUT" HARBOR_SANDBOX=1 \
bash "$SANDBOX" --allow "$(hostport "$S_BASE"),$(hostport "$S_PROXY")" --name "scitab_$(basename "$OUT")" \
     --mount "$AGENT_DIR/scripts:$AGENT_DIR/scripts:ro" --mount "$AGENT_VENV:$AGENT_VENV:ro" \
     --mount "$BASEPY:$BASEPY:ro" --mount "$OUT:$OUT" \
     -- bash -c "$CMD"
rc=$?
echo "agent command exit $rc"

# The pin, proven from the meter's records and not from the source.
if [ -n "${PROBE_DIR:-}" ]; then
  python3 "$HERE/effort_audit.py" "$PROBE_DIR/usage.jsonl" "$OUT/effort_audit.json" \
    || echo "[effort] WARNING: this run is NOT effort-pinned: do not compare its score with an effort-pinned one"
fi

# The run's results split into the instances the optimizer saw and the others (score.py --subset).
RES=$(find "$OUT/results" -name 'scitab_test_results.json' -type f 2>/dev/null)
if test -n "$RES" && test "$(printf '%s\n' "$RES" | wc -l)" = 1; then
  python3 "$HERE/split_overlap.py" "$RES" "$OUT/inputs/rows.json" "$OVERLAP" "$OUT" || rc=10
else
  echo "[score] no single scitab_test_results.json under $OUT/results: nothing to score"; [ "$rc" != 0 ] || rc=4
fi
exit "$rc"
