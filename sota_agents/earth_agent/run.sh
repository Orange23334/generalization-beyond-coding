#!/usr/bin/env bash
# Earth-Agent on EarthBench: the agent-specific part of a run.
#
#     run.sh --benchmark earthbench --ids <ids.json> --out <dir>
#
# Started inside the metered and proxied environment (OPENAI_BASE_URL points at the usage meter,
# OPENAI_API_KEY is set), and inside the egress-control sidecar with exactly the mounts that
# prepare.sh lists in <out>/mounts.txt. Only those mounts are visible there, so every setting comes
# from <out>/inputs/env.sh. The script refuses to start where the scorer's key is visible: the
# agent's tools open files by a model-supplied path.
#
# It runs the agent (earthagent_run.py), then Earth-Agent's answer-extraction step on the small
# model (earthbench_polish.py) through the same meter.
# Output: <out>/records/<id>/record.json and polish.json, <out>/polish_summary.json.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SLUG=""; IDS_FILE=""; OUT=""
ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) SLUG=$2; shift 2;;
    --ids)       IDS_FILE=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$SLUG" = earthbench ] || { echo "run.sh: this recipe runs the benchmark earthbench, not '$SLUG'" >&2; exit 2; }
[ -n "$OUT" ] || { echo "run.sh: --out is required" >&2; exit 2; }

if [ ! -f "$OUT/inputs/env.sh" ]; then
  bash "$HERE/prepare.sh" "${ARGS[@]}" || exit $?
fi
# shellcheck source=/dev/null
. "$OUT/inputs/env.sh"
mkdir -p "$TMPDIR"
[ -w "${HOME:-/nonexistent}" ] || export HOME=$OUT/home
test -n "${OPENAI_BASE_URL:-}" || { echo "refusing: OPENAI_BASE_URL is empty (the usage meter is not configured)" >&2; exit 3; }
test -n "${OPENAI_API_KEY:-}" || { echo "refusing: OPENAI_API_KEY is empty" >&2; exit 3; }
test ! -e "$AGENT_DIR/extracted_tool_calls_GT.json" || { echo "refusing: the scorer key is visible here. Run this script inside the sidecar with the mounts of $OUT/mounts.txt." >&2; exit 9; }
test ! -e "$AGENT_DIR/evaluate_langchain" || { echo "refusing: the released expert trajectories are visible here" >&2; exit 9; }
grep -q gt_answer "$AGENT_DIR/benchmark/question.json" && { echo "refusing: the visible question.json still carries gt_answer" >&2; exit 9; }
cd "$AGENT_DIR" || exit 6
PYJ=$AGENT_VENV/bin/python
RESUME=""; [ "${EARTHAGENT_RESUME:-0}" = 1 ] && RESUME="--resume"
# shellcheck disable=SC2086
"$PYJ" "$RECIPE_DIR/earthagent_run.py" --output-dir "$OUT/records" $RESUME --only "$RUN_IDS"; rc=$?
echo "[run] runner exit $rc; the extraction step runs next, on the same meter"
"$PYJ" "$RECIPE_DIR/earthbench_polish.py" --records "$OUT/records" --only "$RUN_IDS" --model "$EARTHBENCH_POLISH_MODEL" \
    --skip-existing --out "$OUT/polish_summary.json" \
  || echo "[run] extraction step failed; the raw answers are kept and the scorer will say so"
exit $rc
