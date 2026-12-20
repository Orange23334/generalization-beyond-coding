#!/usr/bin/env bash
# Earth-Agent on EarthBench: host-side preparation of one run.
#
#     prepare.sh --benchmark earthbench --ids <ids.json> --out <dir>
#
# Runs on the host, before the agent starts and outside any sandbox. It checks the clone, maps the
# requested ids to question numbers, writes the gold-stripped inputs and the mount list:
#   <out>/inputs/question.json        question text and choices without gt_answer and dialogs
#   <out>/inputs/spec/                dataset_adapter.py with a gold-stripped source cache and a stand-in
#                                     for compare/paths.py that points the adapter at it
#   <out>/inputs/env.sh               every setting run.sh needs, resolved
#   <out>/inputs/ids.txt              the requested ids (also the scorer's denominator)
#   <out>/mounts.txt                  one bind mount per line (src:dst[:ro]) for the sidecar
#
# GOLD. Two gold files ship in the agent's own clone and BOTH stay outside every mount:
#   <clone>/extracted_tool_calls_GT.json   (final_answer: the scorer's key)
#   <clone>/benchmark/question.json        (evaluation[i].gt_answer.whitelist)
# and so do the benchmark's cached copies, the released expert trajectories (evaluate_langchain/,
# training_free_*) and the emitted task folders. Earth-Agent's tools open files by a MODEL-SUPPLIED
# path (get_filelist, every raster reader), so anything mounted is reachable by a tool call. The clone
# is therefore never mounted whole, and run.sh refuses to start where the key is visible.
#
# Needs: AGENT_DIR (patched clone), AGENT_VENV (the conda environment), the variables of compare/env.sh.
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
refuse() { echo "refusing: $1" >&2; exit "${2:-3}"; }
[ "$SLUG" = earthbench ] || refuse "this recipe runs the benchmark earthbench, not '$SLUG'" 2
[ -f "$IDS_FILE" ] || refuse "--ids $IDS_FILE is not a file" 2
[ -n "$OUT" ] || refuse "--out is required" 2
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)

EA=${AGENT_DIR:?AGENT_DIR (the patched Earth-Agent clone) is required}
EA=$(cd "$EA" && pwd)
ENVDIR=${AGENT_VENV:?AGENT_VENV (the conda environment of environment.yml) is required}
PYE=$ENVDIR/bin/python
SPECDIR=$COMPARE_REPO/benchmarks/$SLUG
# The folder in which the benchmark's adapter keeps the files it fetched (question.json and the
# scorer's key under github/, the file listings under hf_tree/).
EB_CACHE=${EARTHBENCH_SOURCE_CACHE:-$COMPARE_WORK/datasets/$SLUG}
RUNNER=$HERE/earthagent_run.py
SHIM=$HERE/earthagent_backbone_shim.py
POLISH=$HERE/earthbench_polish.py
MODEL=${EARTHAGENT_MODEL:-$BACKBONE_MODEL}
POLISH_MODEL=${EARTHBENCH_POLISH_MODEL:-$SMALL_MODEL}
GOLD_GT=$EA/extracted_tool_calls_GT.json
GOLD_Q=$EA/benchmark/question.json

# The usage meter of the run is started after this script, in the same environment. It records the
# request parameters before it removes the keys named in METER_STRIP_KEYS, so with that variable set
# the log could say "medium" for calls that were forwarded without an effort.
[ -z "${METER_STRIP_KEYS:-}" ] || refuse "METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it for this run" 2

# --- clone, patches, runner: the agent under test is exactly what the recipe says -----------------
test -x "$PYE" || refuse "$PYE missing"
# Patch 0001: with GDAL 3.4.1 Driver.Create rejects a pathlib.Path, so without it no raster tool writes.
grep -q 'str(TEMP_DIR / output_path)' "$EA/agent/tools/Analysis.py" || refuse "patch 0001 (GDAL output paths as strings) is not applied"
# Patch 0002 resolves the expert-model table from the module's location, so the file must be in the
# clone AND mounted.
grep -q "benchmark', 'model_results.csv'" "$EA/agent/tools/Perception.py" || refuse "Perception.py does not resolve model_results.csv relative to the repository (patch 0002)"
grep -q "elif model_name == 'SM3Det':" "$EA/agent/tools/Perception.py" || refuse "patch 0003 (SM3Det served from the shipped table) is not applied"
test -s "$EA/benchmark/model_results.csv" || refuse "benchmark/model_results.csv missing"
python3 "$HERE/check_sys_prompt.py" "$RUNNER" "$EA/scripts/langchain_gpt5_autoplan.py" || refuse "the runner's SYS_PROMPT differs from the clone's sys_prompt"
grep -q '^EFFORT_ENV = "EARTHAGENT_REASONING_EFFORT"$' "$RUNNER" && grep -q 'MultiServerMCPClient(tool_servers(tool_tmp))' "$RUNNER" \
  || refuse "the runner lacks the effort setting or the per-question tool directory"
grep -q 'polish_answer.py::gpt4o_polish_answer' "$POLISH" || refuse "$POLISH is not upstream's extraction step"
"$PYE" -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$POLISH" || refuse "$POLISH does not parse under the run interpreter"
# A record that is already there is skipped only on request (the runner's --resume does not look at
# whether the earlier attempt succeeded).
if [ "${EARTHAGENT_RESUME:-0}" != 1 ] && ls "$OUT"/records/*/record.json >/dev/null 2>&1; then
  refuse "$OUT/records already holds records; use a new --out, or set EARTHAGENT_RESUME=1 to keep them and run only the missing ids"
fi

# --- ids, and the question numbers they mount -------------------------------------------------------
IDS=$(python3 "$HERE/ids_arg.py" "$IDS_FILE") || refuse "could not read ids from $IDS_FILE" 6
echo "[ids] $IDS"
# Question numbers come from the gold key's ORDER (question_index only; `final_answer` is never read
# here and never enters the sandbox).
QNUMS=$(python3 -c "
import json
gt=json.load(open('$EB_CACHE/github/ca1dfaef7506/extracted_tool_calls_GT.json'))
assert len(gt)==247
print(' '.join(gt[i]['question_index'].replace('question','') for i in [int(x) for x in '$IDS'.split(',')]))") \
  || refuse "could not map instance ids to question numbers (is the benchmark materialized? its source cache is expected at $EB_CACHE; EARTHBENCH_SOURCE_CACHE names another folder)" 6
# The rasters: <clone>/benchmark/data links to the benchmark's data cache (question{N}/ folders).
HFC=${EARTHBENCH_DATA_DIR:-$(readlink -f "$EA/benchmark/data")}
test -d "$HFC" || refuse "$EA/benchmark/data does not resolve to a directory (link it to the benchmark's data, or set EARTHBENCH_DATA_DIR)"
DATA_MOUNTS=()
for n in $QNUMS; do
  test -d "$HFC/question$n" || refuse "rasters for question$n not reachable under $HFC"
  DATA_MOUNTS+=("$HFC/question$n:$EA/benchmark/data/question$n:ro")
done
echo "[data] question numbers: $QNUMS"

# --- gold-stripped inputs ---------------------------------------------------------------------------
JI=$OUT/inputs
mkdir -p "$JI/spec" "$OUT/records" "$OUT/tmp" "$OUT/home"
python3 "$HERE/strip_gold.py" "$SPECDIR" "$EB_CACHE" "$JI" "$IDS" || { rm -rf "$JI"; refuse "gold-stripped inputs not written" 6; }
# The queries the model is given must not move because of the stripping.
AGENT_DIR=$EA "$PYE" "$HERE/check_queries.py" "$RUNNER" "$GOLD_Q" "$JI/question.json" || { rm -rf "$JI"; refuse "the gold-stripped question.json changes the prompt" 6; }
echo "$IDS" > "$JI/ids.txt"

cat > "$JI/env.sh" <<ENVSH
# Generated by sota_agents/earth_agent/prepare.sh; sourced by run.sh.
export USER=$(id -un) LOGNAME=$(id -un) PYTHONDONTWRITEBYTECODE=1
export AGENT_DIR=$EA
export AGENT_VENV=$ENVDIR
export RECIPE_DIR=$HERE
export RUN_IDS=$IDS
export TMPDIR=$OUT/tmp
export EARTHAGENT_DIR=$EA
export EARTHBENCH_ADAPTER_DIR=$JI/spec
# The adapter copy imports compare.paths for its dataset folder; $JI/spec holds a stand-in that
# names the stripped cache (strip_gold.py). The repository itself is not mounted.
export PYTHONPATH=$JI/spec
export EARTHAGENT_REASONING_EFFORT=medium
export EARTHAGENT_MODEL=$MODEL
export EARTHAGENT_MAX_CONSECUTIVE_FAILURES=3
export EARTHBENCH_POLISH_MODEL=$POLISH_MODEL
export EARTHAGENT_RESUME=${EARTHAGENT_RESUME:-0}
ENVSH

# --- the mount set: every entry is a hole in gold isolation, so each is named and justified ---------
#  <clone>/agent                  the 104 FastMCP tools + config_gpt5.json.example the runner reads
#  benchmark/model_results.csv    the shipped expert-model table. Patch 0002 resolves it from the
#                                 module's location and patch 0003 adds the SM3Det branch, so six of
#                                 the nine model names are served from it (MSCN, RemoteCLIP,
#                                 InstructSAM, RemoteSAM, SAM2, SM3Det). THIS FILE IS GOLD-BEARING and
#                                 is mounted on purpose, declared: the benchmark's RGB key was
#                                 generated from it (NOTES.md).
#  inputs/question.json           question text + choices, gold-stripped, over the clone's own copy
#  benchmark/data/questionN       ONLY the requested instances' rasters, read-only
#  run.sh, runner, shim, polish   four single files, not this folder
#  inputs/                        read-only inside the writable run directory: the stripped adapter
#                                 folder and the settings
#  the conda environment          the interpreter that carries GDAL 3.4.1
#  <out>                          the only writable mount: records, tool directories, HOME, TMPDIR
MOUNTS=(
  "$EA/agent:$EA/agent:ro"
  "$EA/benchmark/model_results.csv:$EA/benchmark/model_results.csv:ro"
  "$JI/question.json:$EA/benchmark/question.json:ro"
  "${DATA_MOUNTS[@]}"
  "$HERE/run.sh:$HERE/run.sh:ro" "$RUNNER:$RUNNER:ro" "$SHIM:$SHIM:ro" "$POLISH:$POLISH:ro"
  "$ENVDIR:$ENVDIR:ro"
  "$OUT:$OUT"
  "$JI:$JI:ro"
)
printf '%s\n' "${MOUNTS[@]}" > "$OUT/mounts.txt"
# Nothing that carries an answer may be inside a mount source. Checked, not asserted in prose.
python3 "$HERE/check_mounts.py" "$OUT/mounts.txt" "$GOLD_GT" "$GOLD_Q" \
    "$EB_CACHE/github" \
    "$EA/evaluate_langchain" "$EA/training_free_results_gpt5" "$EA/training_free_grpo" \
    "$COMPARE_WORK/tasks/$SLUG" "$COMPARE_WORK/instances/$SLUG" \
  || { rm -f "$OUT/mounts.txt"; refuse "a mount would expose gold" 8; }
echo "[mounts] ${#MOUNTS[@]} entries in $OUT/mounts.txt, gold check passed"
