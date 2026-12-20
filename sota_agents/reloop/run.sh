#!/usr/bin/env bash
# ReLoop: the agent-specific part of one IndustryOR run.
#
#     run.sh --benchmark industryor --ids <ids.json> --out <run folder>
#
# Started by `python -m compare sota run reloop industryor --ids ...` inside the metered and proxied
# environment (compare/metering/probe.sh), which provides OPENAI_BASE_URL (the usage meter),
# OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY, PROBE_DIR, AGENT_DIR (the patched clone),
# AGENT_VENV (its Python environment) and the variables of compare/env.sh.
#
# What runs: upstream run_ablation.py on the released IndustryOR file with behavioral testing on
# (--enable-cpt: CoT generation, L1 and L2 verification), 3 workers, on the host (sandbox: host)
# behind the egress proxy, which admits only the model endpoint. ReLoop executes the Gurobi code
# the model writes; the answer key is the `en_answer` field of the dataset file in the clone.
#
# Patch 0001 makes a gpt-5 / gpt-6 model name take ReLoop's reasoning-model branch
# (max_completion_tokens, no temperature) and adds reasoning_effort from RELOOP_REASONING_EFFORT.
# BACKBONE_MODEL must therefore START WITH gpt-5 or gpt-6; any other name silently takes the
# non-reasoning branch (temperature 0, no effort).
set -u
unset METER_STRIP_KEYS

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
[ "$SLUG" = industryor ] && [ -n "$IDS" ] && [ -n "$OUT" ] || { echo "usage: run.sh --benchmark industryor --ids <ids.json> --out <run folder>" >&2; exit 2; }
: "${AGENT_DIR:?AGENT_DIR (the patched clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
: "${OPENAI_BASE_URL:?OPENAI_BASE_URL is not set: run.sh must be started inside the metered environment}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
PY="$AGENT_VENV/bin/python"
WORKERS=${RELOOP_WORKERS:-3}
DATA=$AGENT_DIR/data/IndustryOR_fixedV2.jsonl
INSTANCES=$COMPARE_WORK/instances/industryor/_cmp/variables   # written by compare/harness/materialize.py
for p in "$PY" "$IDS" "$DATA" "$INSTANCES" "$AGENT_DIR/run_ablation.py"; do test -e "$p" || { echo "refusing: missing $p"; exit 5; }; done
grep -q 'REASONING_PREFIXES' "$AGENT_DIR/run_ablation.py" \
  || { echo "refusing: run_ablation.py does not carry patch 0001 (reasoning effort)"; exit 5; }
case "$BACKBONE_MODEL" in gpt-5*|gpt-6*) ;; *)
  echo "refusing: BACKBONE_MODEL=$BACKBONE_MODEL does not start with gpt-5 or gpt-6, so ReLoop would treat it as a non-reasoning model (temperature 0, no reasoning effort)"; exit 5;;
esac
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
test ! -e "$OUT/out" || { echo "refusing: $OUT/out exists (use a new --out)"; exit 3; }
mkdir -p "$OUT/inputs"
cp "$IDS" "$OUT/ids.json"

# The problems of this run, matched to the benchmark's instances by problem id and gold value.
DATASET=$(python3 "$HERE/select_problems.py" "$IDS" "$DATA" "$INSTANCES" "$OUT/inputs/IndustryOR_fixedV2.jsonl" | tee /dev/stderr | tail -1) \
  && test -f "$DATASET" || { echo "refusing: the problem selection failed"; exit 9; }

# Stated explicitly for the record; the patch sends medium when the variable is unset.
export RELOOP_REASONING_EFFORT=medium PYTHONUNBUFFERED=1
cd "$AGENT_DIR" || exit 5
"$PY" run_ablation.py -d "$DATASET" -o "$OUT/out" -m "$BACKBONE_MODEL" \
      --base-url "$OPENAI_BASE_URL" --api-key "$OPENAI_API_KEY" \
      --workers "$WORKERS" --enable-cpt -v
rc=$?
echo "run_ablation.py exit $rc; report: $OUT/out/ablation_report.csv"
exit $rc
