#!/usr/bin/env bash
# Run FrontierAgent (Agent Team mode, open book) on ONE FrontierScience-Research question.
#
#     run.sh --benchmark frontierscience_research --ids <ids.json> --out <run dir>
#
# Started INSIDE the metered and proxied sandbox (compare/metering/probe.sh with HARBOR_SANDBOX=1),
# after prepare.sh has prepared <run dir> on the host and the mounts of <run dir>/mounts.txt were
# handed to the sandbox. The sandbox provides OPENAI_BASE_URL (the usage meter), OPENAI_API_KEY,
# HTTPS_PROXY, HTTP_PROXY, NO_PROXY and SERPER_API_KEY; every other setting (AGENT_DIR, AGENT_VENV,
# BACKBONE_MODEL, SMALL_MODEL, JUDGE_MODEL, the switches) comes from <run dir>/inputs/env.sh.
#
# ONE QUESTION PER SANDBOX. <ids.json> must hold exactly one id. The agent's runner writes
# results/tasks/<id>/task.toml with the rubric in it, and the model shares the uid of the harness,
# so two questions in one sandbox could read each other's rubric. Start one sandbox per id.
#
# What this script fixes, in the order it happens:
#   1. SANDBOX_BACKEND=container: the agent's own container backend. Model-written shell commands
#      run directly in this container, which is the boundary; no nested bubblewrap, no docker socket.
#   2. The model's python3 is the overlay environment <run dir>/toolvenv (FRONTIER_AGENT_TOOL_VENV),
#      checked by tool_env_probe.py before any model call.
#   3. The Jina reader key comes from the file prepare.sh wrote; the hosts the egress proxy
#      denies are also given to the reader path (patch 0008).
#   4. The agent's .env and process environment point every model role at the meter: coordinator
#      and sub-agents on BACKBONE_MODEL, the page summariser on SMALL_MODEL, the in-run judge on
#      JUDGE_MODEL. The profile expands ${OPENAI_BASE_URL} from the PROCESS environment, which wins
#      over .env, so both are set.
#   5. The agent's benchmark runner, with the flags of the paper's setting.
set -uo pipefail
BENCH=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids)       IDS=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$BENCH" = frontierscience_research ] || { echo "run.sh: this recipe runs frontierscience_research only (got '$BENCH')" >&2; exit 2; }
[ -n "$IDS" ] && [ -n "$OUT" ] || { echo "usage: run.sh --benchmark frontierscience_research --ids <ids.json> --out <dir>" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Settings written by prepare.sh on the host. Inside the sandbox only the run directory, the clone
# and this folder are visible, and the sandbox forwards only the endpoint, the proxy and the search key.
[ -f "$OUT/inputs/env.sh" ] || { echo "refusing: $OUT/inputs/env.sh is missing; run prepare.sh on the host first" >&2; exit 5; }
# shellcheck source=/dev/null
. "$OUT/inputs/env.sh"
: "${AGENT_DIR:?AGENT_DIR (the patched FrontierAgent clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the clone) is not set}"
: "${OPENAI_BASE_URL:?OPENAI_BASE_URL (the usage meter) is not set}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
: "${HTTPS_PROXY:?HTTPS_PROXY (the egress proxy) is not set}"
: "${BACKBONE_MODEL:?BACKBONE_MODEL is not set}"
: "${SMALL_MODEL:?SMALL_MODEL is not set}"
FA=$AGENT_DIR
# The container backend is honest only when this container is the boundary.
[ "${HARBOR_SANDBOX:-0}" = 1 ] || { echo "refusing: not inside the sandbox (HARBOR_SANDBOX=1). SANDBOX_BACKEND=container runs model-written commands directly in the current process namespaces." >&2; exit 2; }

# The configuration is this script's, not the caller's.
for v in FRONTIERAGENT_FETCH_DENY_HOSTS SUMMARY_LLM_MODEL SANDBOX_BACKEND APODEX_SANDBOX FRONTIER_AGENT_WORKSPACE_DIR \
         FRONTIER_AGENT_OUTPUTS_DIR FRONTIER_AGENT_INPUTS_DIR FRONTIER_AGENT_CONTAINER_INNER_BWRAP \
         FRONTIER_AGENT_REQUIRE_TOOL_USER FRONTIER_AGENT_TOOL_VENV; do
  [ -z "${!v+x}" ] || { echo "refusing: $v is set in the launching environment" >&2; exit 3; }
done

ID=$("$AGENT_VENV/bin/python" - "$IDS" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ids = d["ids"] if isinstance(d, dict) else d
if len(ids) != 1:
    sys.exit(f"refusing: {len(ids)} ids given; FrontierAgent runs one question per sandbox (see the header of run.sh)")
print(int(ids[0]))
PY
) || exit 3
test -d "$OUT/sandbox/workspace" && test -x "$OUT/toolvenv/bin/python3" \
  || { echo "refusing: $OUT was not prepared by prepare.sh" >&2; exit 5; }
for p in /workspace /outputs /inputs; do
  test -d "$p" || { echo "refusing: $p is not mounted; give the sandbox the mounts of $OUT/mounts.txt" >&2; exit 5; }
done
test ! -e "$OUT/results" || { echo "refusing: $OUT/results exists (one fresh sandbox per question; nothing is resumed)" >&2; exit 3; }
R=$OUT

# ---------------------------------------------------------------- 1. the sandbox backend
# The one line that selects the agent's production path. Both resolvers read it (apodex/sandbox.py,
# plugins/tools/_sandbox.py) and a model-written profile cannot override it. APODEX_IN_CONTAINER
# matches upstream's compose.yaml; it is inert on the benchmark path and is set so that the marker
# and the backend agree.
export SANDBOX_BACKEND=container APODEX_IN_CONTAINER=1

# ---------------------------------------------------------------- 2. the model's python3
# The agent probes <venv>/bin/python3 and then puts <venv>/bin FIRST on the PATH of every
# model-written command, so read_file's `python3 - <path> ...` and the model's own shell get
# upstream's document-readers stack. Fail closed: without it PDF reading fails.
export FRONTIER_AGENT_TOOL_VENV=$OUT/toolvenv
"$FRONTIER_AGENT_TOOL_VENV/bin/python3" "$HERE/tool_env_probe.py" "$OUT/tool_env.json" \
  || { echo "[toolvenv] refusing: the model's python3 is not upstream's document-readers stack" >&2; exit 5; }

# ---------------------------------------------------------------- 3. the reader key and the deny list
# Sourcing prints nothing: `set -a` exports, the value never reaches a log.
if [ -s /run/frontieragent_jina.env ]; then set -a; . /run/frontieragent_jina.env; set +a; fi
# The reader path gets the hosts the egress proxy denies, because behind the reader the proxy sees only
# r.jina.ai. The open mode denies nothing by default; PROBE_DENY_HUGGINGFACE=1 (probe.sh) denies the two
# Hugging Face hosts at the proxy and here. FRONTIERAGENT_EXTRA_DENY_HOSTS adds hosts for a run with
# leaking sites blocked; the same hosts must then be denied by the proxy (PROBE_EXTRA_DENY), and they
# also go to upstream's own operator block list, WEB_DOMAIN_BLACKLIST_EXTRA, which drops listed domains
# from search results as well as fetches.
DENY_HOSTS=""
case "${PROBE_DENY_HUGGINGFACE:-0}" in
  0) ;;
  1) DENY_HOSTS=huggingface.co,hf.co;;
  *) echo "refusing: PROBE_DENY_HUGGINGFACE must be 0 or 1" >&2; exit 2;;
esac
if [ -n "${FRONTIERAGENT_EXTRA_DENY_HOSTS:-}" ]; then
  DENY_HOSTS="${DENY_HOSTS:+$DENY_HOSTS,}$FRONTIERAGENT_EXTRA_DENY_HOSTS"
  export WEB_DOMAIN_BLACKLIST_EXTRA=$DENY_HOSTS
fi
export FRONTIERAGENT_FETCH_DENY_HOSTS=$DENY_HOSTS
echo "[sandbox] WEB_DOMAIN_BLACKLIST_EXTRA=${WEB_DOMAIN_BLACKLIST_EXTRA:-}"
echo "[sandbox] JINA_API_KEY: $( [ -n "${JINA_API_KEY:-}" ] && echo present || echo absent )  FRONTIERAGENT_FETCH_DENY_HOSTS=$FRONTIERAGENT_FETCH_DENY_HOSTS"
echo "[sandbox] uid=$(id -u) gid=$(id -g) SANDBOX_BACKEND=$SANDBOX_BACKEND workspace=$(ls -ld /workspace)"

# ---------------------------------------------------------------- 4. endpoint and model roles
# Open book with the agent's published search backend, Serper. The profile's `web_search_impl:
# original` binds plugins/tools/web_search.py, which reads SERPER_API_KEY and returns NO results
# without it, so a missing key is refused here rather than discovered in the trajectories.
WEB=${FRONTIERAGENT_WEB:-open}
if [ "$WEB" = "open" ] && [ -z "${SERPER_API_KEY:-}" ]; then
  echo "refusing: open book without SERPER_API_KEY -- web_search would return no results" >&2; exit 2
fi
# The in-run judge is the one the agent's harness pins for this split (gpt-5 at reasoning effort
# high, sent with patch 0006, on its own prompt with pass at 7/10). Its verdict is the agent's
# own-instrument score; score.py produces the score the paper counts. The backbone must not judge
# itself. FRONTIERAGENT_MODEL_PREFIXES (patch 0006) names route prefixes of the endpoint's model
# ids, if it has any.
JUDGE=${FRONTIERAGENT_JUDGE_MODEL:-${JUDGE_MODEL:-gpt-5}}
SUMMARY=${FRONTIERAGENT_SUMMARY_MODEL:-$SMALL_MODEL}
TPID=
# GNU timeout (without --foreground) moves itself and everything under it into ITS OWN process
# group, so a TERM sent to this script's group never reaches the runner or its worker. Forward it
# to timeout's group by recorded PID; the worker shares that group.
trap 'if [ -n "$TPID" ]; then kill -TERM -- "-$TPID" 2>/dev/null; for _ in $(seq 1 20); do kill -0 "$TPID" 2>/dev/null || break; sleep 1; done; kill -KILL -- "-$TPID" 2>/dev/null; fi; exit 143' TERM INT HUP

# The agent's harness takes its endpoint from .env in the checkout. Inside the sandbox that path is
# this run's own file (bound over it by the mounts of prepare.sh); the clone is read-only.
cat > "$FA/.env" <<EOT
OPENAI_API_KEY=${OPENAI_API_KEY}
OPENAI_BASE_URL=${OPENAI_BASE_URL}
OPENAI_MODEL=${BACKBONE_MODEL}
JUDGE_API_KEY=${OPENAI_API_KEY}
JUDGE_BASE_URL=${OPENAI_BASE_URL}
JUDGE_MODEL=${JUDGE}
SUMMARY_LLM_BASE_URL=${OPENAI_BASE_URL}
SUMMARY_LLM_MODEL=${SUMMARY}
SUMMARY_LLM_API_KEY=${OPENAI_API_KEY}
EOT
chmod 600 "$FA/.env"
echo "[$(date +%H:%M:%S)] id $ID: pipeline=agent_team proxy=$HTTPS_PROXY meter=$OPENAI_BASE_URL -> $R" | tee -a "$R/run.out"
export OPENAI_BASE_URL
export JUDGE_BASE_URL="$OPENAI_BASE_URL" OPENAI_MODEL="$BACKBONE_MODEL" JUDGE_MODEL="$JUDGE"
# Page summarisation (web_fetch condenses each fetched page). Upstream leaves SUMMARY_LLM_* unset,
# which falls back to the primary model; its docs/eval.md recommends "a small fast model".
export SUMMARY_LLM_BASE_URL="$OPENAI_BASE_URL" SUMMARY_LLM_MODEL="$SUMMARY" SUMMARY_LLM_API_KEY="$OPENAI_API_KEY"
# The backbone's endpoint serves the model at its default temperature only and rejects top_k and
# service_tier=flex. reasoning_effort in this list does not affect the summariser (patch 0003);
# it is kept for the chat-completions filter of patch 0001 (profile.py).
export FRONTIERAGENT_OMIT_SAMPLING="${FRONTIERAGENT_OMIT_SAMPLING:-temperature,top_p,top_k,service_tier,reasoning_effort}"
# Reasoning effort medium, sent explicitly. FRONTIERAGENT_EFFORT and FRONTIERAGENT_SUMMARY_EFFORT are
# left unset on purpose: unset means medium in the profile (gateway_responses.yaml) and in the page
# summariser (patch 0003); only an explicitly empty value omits it.
# The profile must be named: the runner's default profile is benchmark.yaml, which carries no
# `effort` and no `protocol`, so a run without --profile goes to chat completions with sampling
# parameters and sends no effort.
FA_PROFILE="${FA_PROFILE:-gateway_responses}"
echo "  [effort] llm=${FRONTIERAGENT_EFFORT-medium (default)} summariser=${FRONTIERAGENT_SUMMARY_EFFORT-medium (default)} profile=$FA_PROFILE" | tee -a "$R/run.out"
if [ "$WEB" = "open" ]; then WEBFLAG=--web; else WEBFLAG=--no-web; fi
echo "  [web] $WEB" | tee -a "$R/run.out"
# --fs-mode appends the repository's own FrontierScience guide to the coordinator's system prompt
# and is recorded by the runner in results/config.json. FRONTIERAGENT_FS_MODE=0 turns it off.
FS_MODE_FLAG=(); [ "${FRONTIERAGENT_FS_MODE:-1}" = 1 ] && FS_MODE_FLAG=(--fs-mode)

# ---------------------------------------------------------------- 5. the runner
# The agent goes through the egress proxy too: httpx honours HTTPS_PROXY, and patches 0002 and 0005
# make web_fetch and download_file honour it as well. The meter's host is never proxied: a meter
# call sent to the egress proxy is refused there (403) and no model call succeeds.
METER_HOST=$("$AGENT_VENV/bin/python" -c "import sys,urllib.parse;print(urllib.parse.urlsplit(sys.argv[1]).hostname or '')" "$OPENAI_BASE_URL")
NO_PROXY_RUN="${NO_PROXY:-localhost,127.0.0.1}"; case ",$NO_PROXY_RUN," in *",$METER_HOST,"*) ;; *) NO_PROXY_RUN="$NO_PROXY_RUN${METER_HOST:+,$METER_HOST}";; esac
echo "  [proxy] HTTPS_PROXY=$HTTPS_PROXY NO_PROXY=$NO_PROXY_RUN" | tee -a "$R/run.out"
cd "$FA" || exit 5
# Wrapper timeout: above the runner's own per-question ceiling (10800 s), so that the runner, not
# this script, ends a slow question and writes its result. Run in the background and waited on so
# that the TERM trap above can fire while it runs. One question, selected by its row index.
HTTPS_PROXY="$HTTPS_PROXY" HTTP_PROXY="${HTTP_PROXY:-$HTTPS_PROXY}" NO_PROXY="$NO_PROXY_RUN" timeout "${FA_TIMEOUT:-11400}" "$AGENT_VENV/bin/python" -m benchmarks.public.runner.run_subprocess \
  --benchmark frontier_science_research --pipeline agent_team "$WEBFLAG" --concurrency 1 \
  --profile "$FA_PROFILE" --limit 1 --no-shuffle --offset "$ID" ${FS_MODE_FLAG[@]+"${FS_MODE_FLAG[@]}"} \
  --out "$R/results" >> "$R/run.out" 2>&1 < /dev/null &
TPID=$!
echo "  [pids] timeout/runner group $TPID" | tee -a "$R/run.out"
wait "$TPID"; rc=$?
echo "[$(date +%H:%M:%S)] exit $rc" | tee -a "$R/run.out"
exit $rc
