#!/usr/bin/env bash
# CoT + MIPROv2: build the optimized program that run.sh evaluates. THIS IS A MODEL STEP (a build
# makes about 700 calls on the backbone).
#
#     build_program.sh --out <dir>
#
# Start it like run.sh, on the host side of the metered and proxied environment. It runs upstream
# scripts/optimise.py with the repository's own defaults (config/config.yaml: optimizer miprov2,
# auto_mode medium, seed 0, num_threads 1), module cot, dataset hybrid, on the backbone at medium
# effort, inside the egress-control sidecar. The clone is mounted whole and read-only: the build
# needs data/hybrid. The program lands in <out>/program/<model>/cot/miprov2_hybrid/; point
# TABFACT_PROGRAM_DIR at that folder for run.sh.
set -u
unset METER_STRIP_KEYS

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2;;
    *) echo "build_program.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$OUT" ] || { echo "usage: build_program.sh --out <dir>" >&2; exit 2; }
: "${AGENT_DIR:?AGENT_DIR (the patched clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
: "${OPENAI_BASE_URL:?OPENAI_BASE_URL is not set: start this inside the metered environment}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
: "${HTTPS_PROXY:?HTTPS_PROXY is not set}"
PY="$AGENT_VENV/bin/python"
SANDBOX="${COMPARE_SANDBOX:-$COMPARE_REPO/compare/metering/harbor_sandbox.sh}"
for p in "$PY" "$AGENT_DIR/scripts/optimise.py" "$SANDBOX"; do test -e "$p" || { echo "refusing: missing $p"; exit 5; }; done
grep -q '^            reasoning_effort=_effort,$' "$AGENT_DIR/scripts/utils.py" \
  || { echo "refusing: scripts/utils.py does not send reasoning_effort unconditionally (is the patch series applied?)"; exit 5; }
grep -q 'TABFACT_LM_REASONING_EFFORT", "medium").strip() or "medium"' "$AGENT_DIR/scripts/utils.py" \
  || { echo "refusing: empty TABFACT_LM_REASONING_EFFORT does not fall back to medium"; exit 5; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
test ! -e "$OUT/inputs" || { echo "refusing: $OUT/inputs exists (use a new --out)"; exit 3; }
mkdir -p "$OUT/inputs"
"$PY" "$HERE/build_config.py" "$AGENT_DIR" "$OUT/inputs/build_config.yaml" || { echo "refusing: build config not written"; exit 6; }

CMD='if test -e "$PROBE_DIR/dspy_cache"; then echo "refusing: $PROBE_DIR/dspy_cache exists (a fresh per-run DSPy cache is required)"; exit 3; fi; test -n "${OPENAI_API_KEY:-}" || { echo "refusing: OPENAI_API_KEY is empty"; exit 3; }; export DSPY_CACHEDIR="$PROBE_DIR/dspy_cache" LITELLM_LOCAL_MODEL_COST_MAP=True TABFACT_LM_BASE_URL="$OPENAI_BASE_URL" TABFACT_LM_API_KEY="$OPENAI_API_KEY" TABFACT_LM_MODEL='"$BACKBONE_MODEL"' TABFACT_LM_REASONING_EFFORT=medium TABFACT_LM_MAX_TOKENS=16000 PYTHONUNBUFFERED=1 && cd "'"$AGENT_DIR"'/scripts" && "'"$PY"'" optimise.py --config "$PROBE_DIR/inputs/build_config.yaml" --module cot --model_name '"$BACKBONE_MODEL"' --dataset hybrid --optimiser miprov2 --tracking none --num_threads 1 --seed 0 --save_stats --save_path "$PROBE_DIR/program"'

to_bridge() { printf '%s' "${1/127.0.0.1/$DOCKER_BRIDGE_IP}" | sed "s#//localhost#//$DOCKER_BRIDGE_IP#"; }
hostport() { printf '%s' "$1" | sed -E 's#^[a-z]+://##; s#/.*$##'; }
S_BASE=$(to_bridge "$OPENAI_BASE_URL"); S_PROXY=$(to_bridge "$HTTPS_PROXY")
BASEPY=$("$PY" -c 'import sys; print(sys.base_prefix)') || exit 5
MOUNTS=(--mount "$AGENT_DIR:$AGENT_DIR:ro" --mount "$BASEPY:$BASEPY:ro" --mount "$OUT:$OUT")
case "$AGENT_VENV/" in "$AGENT_DIR"/*) ;; *) MOUNTS+=(--mount "$AGENT_VENV:$AGENT_VENV:ro");; esac
OPENAI_BASE_URL="$S_BASE" HTTPS_PROXY="$S_PROXY" HTTP_PROXY="$S_PROXY" \
NO_PROXY="localhost,127.0.0.1,$DOCKER_BRIDGE_IP" PROBE_DIR="$OUT" HARBOR_SANDBOX=1 \
bash "$SANDBOX" --allow "$(hostport "$S_BASE"),$(hostport "$S_PROXY")" --name "scitab_build_$(basename "$OUT")" \
     "${MOUNTS[@]}" -- bash -c "$CMD"
rc=$?
echo "build exit $rc; program: $OUT/program/$BACKBONE_MODEL/cot/miprov2_hybrid/optimised_program.json"
exit $rc
