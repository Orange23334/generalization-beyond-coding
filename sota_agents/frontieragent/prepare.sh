#!/usr/bin/env bash
# Host-side preparation of ONE FrontierAgent sandbox (one question), run before the sandbox starts.
#
#     prepare.sh --benchmark frontierscience_research --ids <ids.json with ONE id> --out <run dir of this question>
#
# Called by `python -m compare sota run frontieragent frontierscience_research`, once per id
# (recipe.yaml: entry.prepare, instance_selection one_per_sandbox). Needs AGENT_DIR (the patched
# clone), AGENT_VENV (its Python environment) and the variables of compare/env.sh; the runner sets
# them. Reads JINA_API_KEY. Makes no model call. It writes <out>/mounts.txt, one bind mount per line
# (SRC:DST[:ro]); the runner hands exactly these to the sandbox (recipe.yaml: mounts). The same by
# hand, for one question (HARBOR_MOUNTS of compare/metering/probe.sh takes them space-separated):
#
#     bash prepare.sh --benchmark frontierscience_research --ids one_id.json --out "$RUN"
#     HARBOR_SANDBOX=1 HARBOR_MOUNTS="$(tr '\n' ' ' < "$RUN/mounts.txt")" ... probe.sh ... \
#         "bash <this folder>/run.sh --benchmark frontierscience_research --ids one_id.json --out $RUN"
#
# What it prepares, and why each piece exists:
#   <out>/inputs/env.sh    the settings run.sh needs inside the sandbox (locations, model names,
#        switches; no key). The sandbox forwards only the endpoint, the proxy and the search key.
#   <out>/sandbox/{workspace,outputs,inputs}  bound at /workspace (rw), /outputs (rw), /inputs (ro). In
#        container mode FrontierAgent's system prompt names these three literal paths, so they cannot be
#        moved with the FRONTIER_AGENT_*_DIR variables without telling the model to write where nothing
#        is mounted.
#   <out>/toolvenv   the overlay environment upstream's Dockerfile bakes at /opt/tool-venv: a venv made
#        with the clone's own interpreter plus one .pth line that adds the clone's site-packages. The
#        agent puts its bin first on the PATH of model-written commands and pipes the read_file reader
#        into its python3. It is built per sandbox because a sandbox is one question and upstream's
#        overlay is one container: nothing a model installs reaches the next question.
#   <out>.host/agent.env   this run's own .env, bound over <clone>/.env. The clone is mounted read-only;
#        run.sh writes the endpoint settings into this file, so the clone is never touched and two runs
#        cannot collide over it.
#   <out>.host/jina.env    the Jina reader key as a mode-600 file, bound read-only at
#        /run/frontieragent_jina.env. A file keeps the key off the `docker run` command line, which is
#        readable by every account of a shared machine. The runner deletes <out>.host after the
#        run (recipe.yaml: after_run remove_host_dir); after a run by hand, delete it yourself.
# The folder <out>.host is deliberately outside <out>: <out> is the HOME of the sandbox, and a key
# file there would be in plain view of every model-written command.
set -u
BENCH=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids)       IDS=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "prepare.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$BENCH" = frontierscience_research ] || { echo "prepare.sh: this recipe runs frontierscience_research only (got '$BENCH')" >&2; exit 2; }
[ -f "$IDS" ] && [ -n "$OUT" ] || { echo "usage: prepare.sh --benchmark frontierscience_research --ids <ids.json> --out <dir>" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"
: "${AGENT_DIR:?AGENT_DIR (the patched FrontierAgent clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the clone) is not set}"
ID=$(python3 - "$IDS" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ids = d["ids"] if isinstance(d, dict) else d
if len(ids) != 1:
    sys.exit(f"refusing: {len(ids)} ids given; FrontierAgent runs one question per sandbox, so prepare one run directory per id")
print(int(ids[0]))
PY
) || exit 3
JINA=${FRONTIERAGENT_JINA:-1}      # 1 = the published Jina reader; 0 = direct fetch, a declared deviation
case "$JINA" in 0|1) ;; *) echo "prepare.sh: FRONTIERAGENT_JINA must be 0 or 1" >&2; exit 2;; esac

# ------------------------------------------------------------------ the client under test
test -x "$AGENT_VENV/bin/python" || { echo "refusing: $AGENT_VENV/bin/python is missing" >&2; exit 5; }
DATASET=$AGENT_DIR/benchmarks/public/datasets/FrontierScience-Research/standardized_data.jsonl
test -s "$DATASET" || { echo "refusing: the agent's FrontierScience-Research dataset is missing ($DATASET); see NOTES.md, Services and data to prepare" >&2; exit 5; }
# A file bind mount needs its target to exist in the read-only clone.
test -e "$AGENT_DIR/.env" || { echo "refusing: $AGENT_DIR/.env does not exist; create an empty one (the per-run .env is bound over it)" >&2; exit 5; }
grep -q '^  effort: \${FRONTIERAGENT_EFFORT:-medium}$' "$AGENT_DIR/workflows/agent_team/profiles/gateway_responses.yaml" \
  || { echo "refusing: patch 0004 (profile gateway_responses.yaml) is not applied" >&2; exit 5; }
grep -q '_routed_through_env_proxy(url)' "$AGENT_DIR/plugins/tools/_bounded_fetch.py" \
  && grep -q '_env_proxy_for(url)' "$AGENT_DIR/plugins/tools/_download_runner.py" \
  || { echo "refusing: patch 0002 is not applied" >&2; exit 5; }
grep -q 'def summary_reasoning_effort' "$AGENT_DIR/frontier_agent/infra/summary_llm.py" \
  && grep -q '_summary_effort()' "$AGENT_DIR/plugins/tools/web_fetch_aligned.py" \
  || { echo "refusing: patch 0003 is not applied" >&2; exit 5; }
# With the reader on, the proxy's deny list cannot be enforced on what the reader fetches without 0008.
grep -q 'def egress_denied_host' "$AGENT_DIR/plugins/tools/_bounded_fetch.py" \
  && grep -q 'not handing it to the Jina reader' "$AGENT_DIR/plugins/tools/web_fetch_aligned.py" \
  || { echo "refusing: patch 0008 is not applied -- with JINA_API_KEY set, r.jina.ai would fetch a denied host server-side and the proxy would see only CONNECT r.jina.ai:443" >&2; exit 5; }
grep -q '_BACKEND_ENV = "SANDBOX_BACKEND"' "$AGENT_DIR/apodex/sandbox.py" \
  || { echo "refusing: apodex/sandbox.py no longer reads SANDBOX_BACKEND" >&2; exit 5; }
# The id space is usable only if the agent's --offset really selects that id.
"$AGENT_VENV/bin/python" - "$DATASET" "$ID" >&2 <<'PY' || exit 6
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
i = int(sys.argv[2])
assert len(rows) == 60, f"the agent's dataset is {len(rows)} rows, not 60"
assert all(str(k) == str(r["task_id"]) for k, r in enumerate(rows)), "task_id no longer equals the row index"
assert 0 <= i < 60, i
print(f"[ids] id {i}: subject {rows[i]['metadata']['subject']}, task_group_id {rows[i]['metadata']['task_group_id']}")
PY

# ------------------------------------------------------------------ a fresh run directory
for p in "$OUT/sandbox" "$OUT/toolvenv" "$OUT/results" "$OUT/inputs" "$OUT.host"; do
  test ! -e "$p" || { echo "refusing: $p exists (one fresh sandbox per question; nothing is resumed)" >&2; exit 3; }
done
mkdir -p "$OUT/inputs" "$OUT/sandbox/workspace" "$OUT/sandbox/outputs" "$OUT/sandbox/inputs" || exit 5
OUT=$(cd "$OUT" && pwd)
( umask 077; mkdir -p "$OUT.host" ) || exit 5

# ------------------------------------------------------------------ the model's tool environment
# The site-packages the overlay bridges: the clone's, read from the clone's own interpreter, the way
# upstream's Dockerfile reads it.
BAKED_SITE=$("$AGENT_VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])') \
  || { echo "refusing: cannot read the clone environment's site-packages" >&2; exit 5; }
"$AGENT_VENV/bin/python" - >&2 <<'PYPIN' || exit 5
import sys
try:
    import pypdf, requests
except Exception as exc:
    sys.exit(f"refusing: the clone environment cannot import the document-readers stack ({exc}); "
             "the overlay would bridge something other than upstream's extra")
got = (pypdf.__version__, requests.__version__)
if got != ("6.16.2", "2.34.2"):
    sys.exit(f"refusing: the clone environment has pypdf/requests {got}, not uv.lock's "
             "('6.16.2', '2.34.2') -- rebuild the environment from requirements.lock")
PYPIN
TV=$OUT/toolvenv
"$AGENT_VENV/bin/python" -m venv --system-site-packages "$TV" >/dev/null \
  || { echo "refusing: could not build the tool environment at $TV" >&2; exit 5; }
TVSITE=$("$TV/bin/python3" -c 'import site; print(site.getsitepackages()[0])') \
  || { echo "refusing: the tool environment at $TV has no site-packages" >&2; exit 5; }
# Upstream's own line (its Dockerfile). `site.addsitedir`, never a bare path: a bare path in a .pth
# is only appended to sys.path, and the .pth files inside the directory it names are not processed,
# which breaks every distribution whose import hook lives in a .pth.
printf 'import site; site.addsitedir("%s")\n' "$BAKED_SITE" > "$TVSITE/frontier_agent_baked.pth" \
  || { echo "refusing: could not write the site-packages bridge into $TVSITE" >&2; exit 5; }
"$TV/bin/python3" -c 'import pypdf, requests, sys; print("[toolvenv]", "pypdf", pypdf.__version__, "requests", requests.__version__, "from", pypdf.__file__)' >&2 \
  || { echo "refusing: the tool environment at $TV cannot import pypdf/requests" >&2; exit 5; }

# ------------------------------------------------------------------ per-run .env and the reader key
( umask 077; : > "$OUT.host/agent.env" ) || exit 5
if [ "$JINA" = 1 ]; then
  [ -n "${JINA_API_KEY:-}" ] || { echo "refusing: FRONTIERAGENT_JINA=1 but JINA_API_KEY is not set (web_fetch would fall back to a plain HTTP fetch on every page). Set FRONTIERAGENT_JINA=0 to run that fallback deliberately." >&2; exit 5; }
  ( umask 077; printf 'JINA_API_KEY=%s\n' "$JINA_API_KEY" > "$OUT.host/jina.env" ) || exit 5
  echo "[jina] key written to $OUT.host/jina.env (mode $(stat -c %a "$OUT.host/jina.env"); the value is never printed)" >&2
else
  ( umask 077; : > "$OUT.host/jina.env" ) || exit 5     # mounted but empty: run.sh sources nothing
  echo "[jina] FRONTIERAGENT_JINA=0: web_fetch falls back to a plain HTTP fetch. Declared deviation from the published backend." >&2
fi

# ------------------------------------------------------------------ mounts: nothing else is visible
#   clone:ro        the agent, and its dataset (the harness asks the question AND judges the answer
#                   in the same worker process, so the dataset must be readable inside)
#   agent.env       this run's .env over that one path, read-write
#   interpreter:ro  the Python installation the environment's bin/python links to
#   recipe:ro       run.sh and tool_env_probe.py
#   <out>:rw        the run directory at its own path
#   sandbox/*       the three paths the container backend and the system prompt both name
# The benchmark's task tree, gold files and evaluator are deliberately NOT mounted.
PYHOME=$(dirname "$(dirname "$(readlink -f "$AGENT_VENV/bin/python")")")
M="$AGENT_DIR:$AGENT_DIR:ro $OUT.host/agent.env:$AGENT_DIR/.env $PYHOME:$PYHOME:ro $HERE:$HERE:ro"
case "$AGENT_VENV/" in "$AGENT_DIR"/*) ;; *) M="$M $AGENT_VENV:$AGENT_VENV:ro";; esac
M="$M $OUT.host/jina.env:/run/frontieragent_jina.env:ro"
M="$M $OUT:$OUT $OUT/sandbox/workspace:/workspace $OUT/sandbox/outputs:/outputs $OUT/sandbox/inputs:/inputs:ro"
echo "$M" | tr ' ' '\n' > "$OUT/mounts.txt"

# ------------------------------------------------------------------ settings for run.sh
# Locations, model names and the optional switches the caller set. No key is written here: this file
# is inside the HOME of the sandbox.
{
  printf 'export AGENT_DIR=%q AGENT_VENV=%q\n' "$AGENT_DIR" "$AGENT_VENV"
  printf 'export BACKBONE_MODEL=%q SMALL_MODEL=%q\n' "$BACKBONE_MODEL" "$SMALL_MODEL"
  for v in JUDGE_MODEL FRONTIERAGENT_JUDGE_MODEL FRONTIERAGENT_SUMMARY_MODEL FRONTIERAGENT_MODEL_PREFIXES \
           FRONTIERAGENT_WEB FRONTIERAGENT_FS_MODE FRONTIERAGENT_EXTRA_DENY_HOSTS PROBE_DENY_HUGGINGFACE FRONTIERAGENT_OMIT_SAMPLING \
           FRONTIERAGENT_EFFORT FRONTIERAGENT_SUMMARY_EFFORT FA_PROFILE FA_TIMEOUT; do
    [ -z "${!v+x}" ] || printf 'export %s=%q\n' "$v" "${!v}"
  done
} > "$OUT/inputs/env.sh"
echo "[prepare] id $ID: $OUT/mounts.txt ($(wc -l < "$OUT/mounts.txt") mounts), $OUT/inputs/env.sh; $OUT.host holds the key file and is removed after the run" >&2
