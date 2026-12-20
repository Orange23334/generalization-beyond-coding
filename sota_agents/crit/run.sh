#!/usr/bin/env bash
# CRIT (MortarBench's ThresholdAgent, confidence threshold 5) on the released MortarBench instances.
#
#     run.sh --benchmark mortarbench --ids <ids.json> --out <dir>
#
# Started by `python -m compare sota run crit mortarbench --ids ...` inside the metered and proxied
# environment: OPENAI_BASE_URL points at the usage meter, OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY,
# NO_PROXY and PROBE_DIR are exported, AGENT_DIR is the patched clone and AGENT_VENV its Python
# environment. The agent runs on the host: nothing on this path executes model-written code (the
# only such code path upstream is its `reflection` agent, which this script refuses).
#
# Writes into <dir>: row_indexes.json (the ids, in the order they were run), eval.out (console of
# eval.py) and results/ (the results file eval.py saved). score.py reads that folder.
#
# Optional variables: MB_ARM (threshold | baseline; default threshold = CRIT), MB_SEED (default 2,
# the seed of upstream's own reproduce command), MB_DATASET (default released90), MB_MODEL (default
# $BACKBONE_MODEL), MORTARBENCH_REASONING_EFFORT (default medium), MORTARBENCH_GATEWAY_PREFIX (set
# it when the endpoint serves the model under a prefixed name, see NOTES.md).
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
    *) echo "usage: run.sh --benchmark mortarbench --ids <ids.json> --out <dir>"; exit 2 ;;
  esac
done
[ "$BENCH" = mortarbench ] || { echo "refusing: CRIT runs on mortarbench, not '$BENCH'"; exit 2; }
[ -f "$IDS_FILE" ] || { echo "refusing: no id file at '$IDS_FILE'"; exit 2; }
[ -n "$OUT" ] || { echo "refusing: --out is required"; exit 2; }

# The usage meter records the request parameters before it strips any key, so a strip list could
# drop a field while the log still claims it was sent. The meter of this run is already running
# with the environment this script inherits, so a strip list is refused here, not unset.
[ -z "${METER_STRIP_KEYS:-}" ] || { echo "refusing: METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it, the run sends its requests unchanged"; exit 5; }

# llm.py builds a Gemini client at module scope, and the installed google-genai raises on a missing
# key, so `import eval` dies before argparse without this. Nothing on this path calls Gemini.
export GEMINI_API_KEY="${GEMINI_API_KEY:-dummy-not-used}"

SLUG=mortarbench
CLONE=${AGENT_DIR:-$COMPARE_AGENTS_DIR/crit}
PY=${AGENT_VENV:-$CLONE/.venv}/bin/python
SPEC=$COMPARE_REPO/benchmarks/$SLUG
DATASET=${MB_DATASET:-released90}           # generated_data/<DATASET>/ -- what the loader wrote
MODEL=${MB_MODEL:-$BACKBONE_MODEL}
SEED=${MB_SEED:-2}                          # the seed of upstream's own reproduce command
QCOL=${MB_QUESTION_COL:-rephrased_question} # eval.py's default, passed explicitly
ARM=${MB_ARM:-threshold}
export MORTARBENCH_REASONING_EFFORT="${MORTARBENCH_REASONING_EFFORT:-medium}"

case "$ARM" in
  threshold) ARM_ARGS="--model_type threshold --confidence_threshold 5" ;;   # CRIT, T = 5
  baseline)  ARM_ARGS="--model_type baseline" ;;
  *) echo "refusing: MB_ARM=$ARM. CRIT is 'threshold'; 'reflection' reaches an unsandboxed"
     echo "          execution of model-written code (agents.py, call_with_python_tool) and must"
     echo "          not run on the host."
     exit 5 ;;
esac

IDS=$(python3 "$HERE/read_ids.py" "$IDS_FILE") || { echo "refusing: cannot read ids from $IDS_FILE"; exit 2; }
IDS_CSV=$(echo "$IDS" | tr ' ' ',')
[ -n "$IDS" ] || { echo "refusing: $IDS_FILE names no ids"; exit 2; }

# --- refusals: nothing below this block calls the model --------------------------------------------
test -d "$CLONE" || { echo "refusing: no MortarBench clone at $CLONE (python -m compare sota setup crit)"; exit 2; }
test -x "$PY" || { echo "refusing: no interpreter at $PY (python -m compare sota setup crit)"; exit 5; }
# A plain `pip install -r requirements.txt` does not make `import eval` work: requirements.txt names
# google-generativeai while llm.py imports `from google import genai` (the google-genai package).
( cd "$CLONE" && "$PY" -c "import eval" ) >/dev/null 2>&1 \
  || { echo "refusing: '$PY -c \"import eval\"' fails in $CLONE (see NOTES.md, environment)."; exit 5; }

# The cache bypass must exist in this checkout. Without it joblib's disk cache replays earlier
# samples: a repeated run makes no model call, and the CRIT arm replays the baseline arm's answers
# on every boolean and account question (the two arms send identical prompts there).
grep -q 'DISABLE_LLM_CACHE' "$CLONE/llm.py" \
  || { echo "refusing: $CLONE/llm.py has no DISABLE_LLM_CACHE bypass"; exit 5; }

# llm.py calls load_dotenv(override=True): a .env in the clone would replace OPENAI_BASE_URL (the
# meter) and OPENAI_API_KEY after they were exported, and the run would go somewhere else.
test ! -e "$CLONE/.env" \
  || { echo "refusing: $CLONE/.env exists and llm.py loads it with override=True"; exit 5; }

NAME=$(basename "$OUT")
test ! -e "$CLONE/results/$NAME" \
  || { echo "refusing: $CLONE/results/$NAME exists (an earlier run of the same name); use a new --out name"; exit 3; }

# The instance set. eval.py reads only generated_data/<dataset>/test_cases/, which upstream does
# not ship; the loader stages the released 90 there (offline, idempotent).
DSDIR=$CLONE/generated_data/$DATASET/test_cases
if [ ! -f "$DSDIR/questions.csv" ]; then
  python3 "$HERE/mortarbench_load_released.py" --clone "$CLONE" --dataset "$DATASET" || exit 2
fi
python3 "$HERE/check_manifest.py" "$DSDIR/_loader_manifest.json" || exit 2
# The two checks below are read from standard input, so that Python's module path starts at the
# working directory (the clone for the second one), and the repository root is added for `compare`.
PYTHONPATH="$COMPARE_REPO${PYTHONPATH:+:$PYTHONPATH}" \
"$PY" - "$SPEC" "$DSDIR/questions.csv" "$IDS_CSV" < "$HERE/check_alignment.py" \
  || { echo "refusing: the staged set does not line up with the benchmark (see above)"; exit 6; }

# Every id must have all three files: eval.py opens ulad.json unguarded, so one missing file kills
# the whole load after the first model calls could already have been made.
for i in $IDS; do
  tc=$(printf 'test_case_%04d' "$((i + 1))")
  for f in bank_statement.json ulad.json metadata.json; do
    test -f "$DSDIR/$tc/$f" || { echo "refusing: $DSDIR/$tc/$f is missing (row index $i)"; exit 2; }
  done
done

# The document must survive eval.py's own loader (see check_document.py).
( cd "$CLONE" && PYTHONPATH="$COMPARE_REPO${PYTHONPATH:+:$PYTHONPATH}" \
    "$PY" - "$SPEC" "$DATASET" "$QCOL" "$IDS_CSV" < "$HERE/check_document.py" ) \
  || { echo "refusing: the document does not survive eval.py's own loader (see above). Do not fix this"
       echo "          with --include_tags: that appends an instruction to every prompt of the agent"
       echo "          that the coding agent does not get. Re-stage with mortarbench_load_released.py."
       exit 7; }

# --- the run ---------------------------------------------------------------------------------------
mkdir -p "$OUT"
python3 -c "import json,sys; json.dump([int(x) for x in sys.argv[2:]], open(sys.argv[1], \"w\"))" "$OUT/row_indexes.json" $IDS

echo "arm $ARM   ids $IDS_CSV   trials 1   model $MODEL   seed $SEED   question_col $QCOL"
# eval.py has no concurrency flag: it runs min(10, number of ids) instances at once for a model id
# without "/" (eval.py, worker_cap). Each instance makes two sequential calls (answer, then clean).
rc=0
( cd "$CLONE" || exit 2
  export DISABLE_LLM_CACHE=1 PYTHONUNBUFFERED=1
  "$PY" -c 'import os,sys; sys.exit(0 if os.environ.get("DISABLE_LLM_CACHE")=="1" else 1)' \
    || { echo "refusing: DISABLE_LLM_CACHE did not reach the process"; exit 9; }
  # shellcheck disable=SC2086
  "$PY" eval.py --model_id "$MODEL" --dataset_path "$DATASET" --question_col "$QCOL" \
    --row_indexes $IDS --trials 1 --seed "$SEED" \
    --results_dir "$NAME" $ARM_ARGS 2>&1
) | tee "$OUT/eval.out"
rc=${PIPESTATUS[0]}

# eval.py writes one results file into a fresh timestamped folder under results/<name>/ at the very
# end, and with patch 0003 the finished rows plus MISSING_ROW_INDEXES.txt when it aborts.
if [ -d "$CLONE/results/$NAME" ]; then
  mkdir -p "$OUT/results" && cp -r "$CLONE/results/$NAME/." "$OUT/results/"
fi
echo "eval.py exit $rc; results in $OUT/results"
exit "$rc"
