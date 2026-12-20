#!/usr/bin/env bash
# ARK on STaRK-PrimeKG: the agent-specific part of a run.
#
#   run.sh --benchmark stark --ids <ids.json> --out <dir>
#
# Started inside the metered and proxied environment (OPENAI_BASE_URL is the usage meter,
# OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY are set), with AGENT_DIR = the patched clone and
# AGENT_VENV = its Python environment. Under the sidecar sandbox, prepare.sh has been run on the
# host first and the sandbox carries the mounts of <dir>/mounts.txt; without a sandbox this script
# calls prepare.sh itself, and $AGENT_DIR/data/qa/prime must then already be the question file
# without answers (the preflight refuses otherwise).
#
# The operating point is the one of the ARK paper (its Appendix A.2): n = 3 parallel agents and
# T_max = 20 steps, BM25 search. The CLI default for --max_steps is 30, so both are passed.
# The model is addressed as openai/responses/<model>: LiteLLM's `responses/` bridge sends the
# Responses API, because the backbone refuses function tools together with a reasoning effort on
# chat completions. Records: <dir>/experiments/prime/graph_explorer_<model>/test/<query id>.json.
# main.py skips a query whose record exists, so a run into the same <dir> resumes.
#
# Exit code: the status of main.py | 3 preflight or setup failure | 6 main.py ended normally but
# some requested question has no record.
set -u
# pipefail, because the command below ends in a pipe. Without it the exit status of the run would be
# grep's, and an agent that died would be recorded as a clean exit.
set -o pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
[ -f "$HERE/../../compare/env.sh" ] && . "$HERE/../../compare/env.sh"

ARGS=("$@"); BENCH=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids) shift 2;;
    --out) OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$BENCH" = stark ] || { echo "run.sh: this recipe runs the benchmark stark, not '$BENCH'" >&2; exit 2; }
[ -n "$OUT" ] || { echo "run.sh: --out is required" >&2; exit 2; }
[ -f "$OUT/.prepared" ] || bash "$HERE/prepare.sh" "${ARGS[@]}" || exit $?
OUT=$(cd "$OUT" && pwd)

set -a
# shellcheck source=/dev/null
. "$OUT/run.env"
set +a
export AGENT_DIR=${AGENT_DIR:?AGENT_DIR is the patched ARK clone}
AGENT_VENV=${AGENT_VENV:-$AGENT_DIR/.venv}
MODEL=${BACKBONE_MODEL:-gpt-5.6-sol}

# Without a sandbox there is no mount of <dir>/experiments over the clone's data/experiments: link it.
if [ ! "$AGENT_DIR/data/experiments" -ef "$OUT/experiments" ]; then
  [ -L "$AGENT_DIR/data/experiments" ] && rm "$AGENT_DIR/data/experiments"
  if [ -e "$AGENT_DIR/data/experiments" ]; then
    rmdir "$AGENT_DIR/data/experiments" 2>/dev/null || { echo "refusing: $AGENT_DIR/data/experiments holds an earlier run; move it away" >&2; exit 3; }
  fi
  ln -s "$OUT/experiments" "$AGENT_DIR/data/experiments" || exit 3
fi

# USER/LOGNAME are needed, not cosmetic: torch calls getpass.getuser() at import, a container has no
# passwd entry for the caller's uid, and the import then fails with "No username set in the environment".
export USER="${USER:-compare}" LOGNAME="${LOGNAME:-${USER:-compare}}" PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR="$OUT/.torchinductor"
export LITELLM_LOCAL_MODEL_COST_MAP=True
export ARK_LLM_TIMEOUT=600 ARK_REASONING_EFFORT=medium
export ARK_INSTANCE_INDICES
python3 "$HERE/preflight_inside.py" || exit 3
cd "$AGENT_DIR" || exit 3
"$AGENT_VENV/bin/python" main.py --graph_name prime --model_name "openai/responses/$MODEL" \
  --split test --number_of_agents 3 --max_steps 20 2>&1 | grep -v "RuntimeWarning\|frozen site"
rc=$?

# The record audit. main.py logs a question whose calls failed (a rate limit, a timeout) and moves
# on: the question has no record and the process still ends with status 0. The run is complete when
# every requested question has a record. A run started again into the same folder attempts only
# the questions without one, which is how a run is completed.
MISSING=$(python3 -c '
import glob, json, sys
out = sys.argv[1]
qids = json.load(open(out + "/inputs/ids.json"))["query_ids"]
print(" ".join(str(q) for q in qids
               if not glob.glob("%s/experiments/prime/graph_explorer_*/test/%s.json" % (out, q))))' "$OUT") || exit 3
if [ -n "$MISSING" ]; then
  echo "[audit] query ids with no record: $MISSING"
  echo "[audit] start the run again with the same run folder: main.py skips the questions that have a record"
  [ "$rc" != 0 ] || rc=6
else
  echo "[audit] every requested question has a record"
fi
exit "$rc"
