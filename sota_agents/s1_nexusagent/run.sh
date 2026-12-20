#!/usr/bin/env bash
# S1-NexusAgent on biomni_eval1, chembench or matscibench: one fresh network jail per question.
#
#     run.sh --benchmark <slug> --ids <ids.json> --out <dir> [--questions <file.jsonl>] [--timeout S]
#            [--verify-only] [--dry-run]
#
# Started by `python -m compare sota run s1_nexusagent <benchmark> --ids ...` INSIDE the metered and proxied
# environment of compare/metering/probe.sh: OPENAI_BASE_URL points at the run's usage meter, HTTPS_PROXY at the
# run's egress proxy. Because this agent brings its own sandbox (recipe.yaml: sandbox own), the meter and the
# proxy must ALSO listen on the Docker bridge. The runner arranges that: it starts probe.sh with
# PROXY_SANDBOX_BIND=$DOCKER_BRIDGE_IP and PROXY_SANDBOX_CIDR=<the bridge network>, and without the Harbor
# sidecar wrapper. SIDECAR_IMAGE (the egress-control sidecar image, compare/metering/README.md) has no default.
#
# Per question, three containers:
#
#   sidecar  Harbor's egress-control image. It owns the network namespace: nftables sends every outbound TCP
#            connection to gost and rejects non-TCP; gost admits only the meter and the proxy (IP:PORT). gost
#            protocol sniffing is off (harbor_gost_nosniff.yaml: with sniffing on, plain-HTTP responses slower
#            than 15 s are cut).
#   sandbox  ghcr.io/agent-infra/sandbox joined to the sidecar, where model-written code runs. Unlike upstream's
#            compose file: NO published port (the unauthenticated root API on 9001 is gone), NO /tmp/nexus_temp
#            mount, default seccomp, only the agent's workflow/ package and the tool layer mounted, both
#            read-only, and on biomni_eval1 the E1 data lake, read-only at /data/biomni_data/data_lake, the
#            path the task's prompt names. Its code reaches the web only through the logging proxy.
#   runner   the agent's own process (s1_nexusagent_run.py --external-sandbox) in a container of the same image
#            joined to the same namespace, talking to the sandbox on 127.0.0.1:8080. The checkout is read-only
#            and its nexus_agent.log -- which would hold earlier questions' answers -- is masked by a fresh
#            empty file. The question file is gold-stripped. Its model calls go to the meter; everything else
#            only through the proxy.
#
# All three are removed by recorded ID after the question (never by name). Nothing listens on the host but the
# meter and the proxy, which accept only the bridge's clients.
#
# biomni_eval1 runs in the benchmark's official setting, the task's own: the E1 data lake (BIOMNI_LAKE_DIR, default
# $COMPARE_WORK/datasets/biomni_data_lake, checked with benchmarks/biomni_eval1/tools/biomni_lake.py) mounted
# read-only in the sandbox, and open web access (recipe.yaml network: ALL). The questions are the prompts of the
# coding agent's task set of that setting (S1_BIOMNI_TASKS, default $COMPARE_WORK/tasks/biomni_eval1_datalake,
# written by benchmarks/biomni_eval1/tools/make_datalake_tasks.py), each followed by the ANSWER line.
#
# Records: <dir>/out/<id>.json (one per question, failures included), logs in <dir>/logs. A question whose
# record says status ok is skipped, so an interrupted run can be continued with the same command.
# The question file with gold answers is built OUTSIDE <dir> (in <dir>.stage, never mounted).
#
# --verify-only: bring one jail up per id, run the zero-cost checks (s1_jail_verify.py, s1_jail_verify_sandbox.py)
#                and tear it down; no model call.
# --dry-run:     every preflight runs and the command of each id is printed; no container is started.
#
# EXIT CODES
#    2  a bad argument, a missing environment variable, or a sandbox-timeout value out of range
#    3  the sidecar or the sandbox did not come up
#    5  a preflight failed: tool layer, patch marker, data lake, question build, gold strip, gold inside the run directory
#  143  INT/TERM
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../../compare/env.sh
. "$HERE/../../compare/env.sh"

BENCH=""; IDS_FILE=""; RUN=""; QSRC=""; TIMEOUT=""; VERIFY=0; DRYRUN=0
while [ $# -gt 0 ]; do case "$1" in
  --benchmark) BENCH=$2; shift 2;; --ids) IDS_FILE=$2; shift 2;; --out) RUN=$2; shift 2;;
  --questions) QSRC=$2; shift 2;; --timeout) TIMEOUT=$2; shift 2;;
  --verify-only) VERIFY=1; shift;; --dry-run) DRYRUN=1; shift;;
  *) echo "s1_jail: unknown argument $1" >&2; exit 2;; esac; done
[ -n "$BENCH" ] && [ -n "$IDS_FILE" ] && [ -n "$RUN" ] || { echo "usage: run.sh --benchmark <slug> --ids <ids.json> --out <dir>" >&2; exit 2; }

# The per-question budget of each benchmark (seconds).
case "$BENCH" in
  biomni_eval1) : "${TIMEOUT:=3600}";;
  chembench)    : "${TIMEOUT:=1800}";;
  matscibench)  : "${TIMEOUT:=3600}";;
  *) echo "s1_jail: --benchmark must be biomni_eval1, chembench or matscibench" >&2; exit 2;;
esac

: "${OPENAI_BASE_URL:?run inside the metered environment (compare/metering/probe.sh)}"
: "${OPENAI_API_KEY:?}"; : "${HTTPS_PROXY:?run inside the metered environment (compare/metering/probe.sh)}"
: "${PROXY_SANDBOX_BIND:?start the metered environment with PROXY_SANDBOX_BIND=\$DOCKER_BRIDGE_IP and PROXY_SANDBOX_CIDR, so the meter and the proxy also listen on the bridge}"

# The backbone, under the names the agent reads. S1-NexusAgent reads DEEPSEEK_*; every role runs on the
# backbone model, and the key is the endpoint's key.
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-$OPENAI_API_KEY}"
export DEEPSEEK_V3_MODEL="$BACKBONE_MODEL" DEEPSEEK_V3_2_MODEL="$BACKBONE_MODEL" SEARCH_MODEL="$BACKBONE_MODEL"
# workflow/tools/__init__.py builds an OpenAIEmbeddings at import time and the client validates a key in its
# constructor, but the object only ever gets add_documents([]): no request is made. A dummy is correct.
export EMBEDDING_API_KEY=dummy-not-used

# NEXUS_UPSTREAM_SEARCH is honoured from the environment. 1 (the default) sends the agent's web_search to TAVILY, as its released tool registry does. With it off, the agent uses the
# model PROVIDER's own web_search through this run's meter instead (patch 0006).
#
# THE VALUE IS READ THE WAY PATCH 0007 READS IT (workflow/tools/normal.py:_env_flag): after trimming and
# lower-casing, "", 0, false, no and off select the PROVIDER path, anything else selects TAVILY. The key is
# demanded exactly when Tavily will run, and forwarded only then.
NEXUS_UPSTREAM_SEARCH="${NEXUS_UPSTREAM_SEARCH-1}"     # unset -> 1; an explicit "" stays "" (= off)
case "$(printf '%s' "$NEXUS_UPSTREAM_SEARCH" | tr '[:upper:]' '[:lower:]' | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')" in
  ""|0|false|no|off) UPSTREAM_SEARCH_MODE=provider;;
  *)                 UPSTREAM_SEARCH_MODE=tavily;;
esac
TAVILY_FWD=0; TAVILY_ENV=""          # TAVILY_ENV names the variable to forward into the SANDBOX; empty = not forwarded
# THE KEY GOES TO THE SANDBOX ONLY. The runner process does import workflow.tools (workflow/nodes/execute.py:20),
# and workflow/tools/tools_config.py:25 copies TAVILY_API_KEY out of the environment at import -- but normal.py
# reads that copy only inside search(), and under --external-sandbox no tool function is ever called in the
# runner: codeact_remote.py turns each call into source text (`from workflow.tools... import f; result = f(...)`)
# and executes it in the sandbox's Jupyter. The process that talks to the meter and the proxy gets no search key.
if [ "$UPSTREAM_SEARCH_MODE" = tavily ]; then
  # an explicit test, not ${TAVILY_API_KEY:?...}: bash 5.0 prints that word UNEXPANDED when it holds a quote
  [ -n "${TAVILY_API_KEY:-}" ] || { echo "s1_jail: NEXUS_UPSTREAM_SEARCH='$NEXUS_UPSTREAM_SEARCH' selects Tavily (patch 0007: anything but ''/0/false/no/off does) and TAVILY_API_KEY is empty; export the key, or set NEXUS_UPSTREAM_SEARCH=0 for the provider path" >&2; exit 2; }
  export TAVILY_API_KEY; TAVILY_FWD=1; TAVILY_ENV=TAVILY_API_KEY
fi
echo "[s1_jail] search: NEXUS_UPSTREAM_SEARCH='$NEXUS_UPSTREAM_SEARCH' -> $UPSTREAM_SEARCH_MODE (Tavily key forwarded: $TAVILY_FWD)"
# S1_SEARCH_EXCLUDE_DOMAINS (comma-separated; Tavily exclude_domains, patch 0006) reaches the RUNNER when the
# caller sets it. The agent's search() runs in the SANDBOX, and workflow/tools/normal.py reads the variable at
# import in the process that imports it, so the list takes effect only with S1_SEARCH_EXCLUDE_IN_SANDBOX=1,
# which forwards it to the sandbox as well. Default 0: Tavily then receives the patch's own default
# (https://huggingface.co).
EXCLUDE_IN_SANDBOX="${S1_SEARCH_EXCLUDE_IN_SANDBOX:-0}"
case "$EXCLUDE_IN_SANDBOX" in 0|1) ;; *) echo "s1_jail: S1_SEARCH_EXCLUDE_IN_SANDBOX must be 0 or 1" >&2; exit 2;; esac
EXCLUDE_SBX_ENV=""
[ "$EXCLUDE_IN_SANDBOX" = 1 ] && [ -n "${S1_SEARCH_EXCLUDE_DOMAINS+x}" ] && EXCLUDE_SBX_ENV=S1_SEARCH_EXCLUDE_DOMAINS

# PATCH 0008'S SANDBOX TIMEOUTS, SET EXPLICITLY HERE AND RECORDED PER QUESTION. Names and defaults are the
# patch's own (workflow/codeact_remote.py):
#   S1_SANDBOX_EXEC_TIMEOUT    seconds the SANDBOX may spend on one cell (the `timeout` field of
#                              POST /v1/jupyter/execute). Default 300 = the image's documented ceiling.
#                              0 omits the field, which is upstream's exact request and the image's 30 s.
#   S1_SANDBOX_HTTP_TIMEOUT    seconds the CLIENT waits for that request. Default max(exec, 300) + 60,
#                              and it must stay strictly longer than the execution timeout.
#   S1_SANDBOX_SESSION_TIMEOUT seconds for session create/delete (control plane). Default 60.
# The patch clamps an out-of-range value silently; the jail refuses instead (exit 2), because a
# record that says 400 while the sandbox ran under 300 must not be produced. Empty means unset.
_uint() { case "${1-}" in ''|*[!0-9]*) return 1;; *) return 0;; esac; }
S1_SANDBOX_EXEC_TIMEOUT="${S1_SANDBOX_EXEC_TIMEOUT:-300}"
_uint "$S1_SANDBOX_EXEC_TIMEOUT" && [ "$S1_SANDBOX_EXEC_TIMEOUT" -le 300 ] \
  || { echo "s1_jail: S1_SANDBOX_EXEC_TIMEOUT='$S1_SANDBOX_EXEC_TIMEOUT' must be an integer 0..300 (0 = omit the field = the image's 30 s; 300 = its documented ceiling, which patch 0008 would clamp to silently)" >&2; exit 2; }
_http_default=360   # the patch's max(exec, 300) + 60, with exec <= 300 already enforced above, is always 360
S1_SANDBOX_HTTP_TIMEOUT="${S1_SANDBOX_HTTP_TIMEOUT:-$_http_default}"
_uint "$S1_SANDBOX_HTTP_TIMEOUT" && [ "$S1_SANDBOX_HTTP_TIMEOUT" -gt "$S1_SANDBOX_EXEC_TIMEOUT" ] \
  || { echo "s1_jail: S1_SANDBOX_HTTP_TIMEOUT='$S1_SANDBOX_HTTP_TIMEOUT' must be an integer strictly greater than S1_SANDBOX_EXEC_TIMEOUT=$S1_SANDBOX_EXEC_TIMEOUT (patch 0008 would bump it to exec+60 silently)" >&2; exit 2; }
S1_SANDBOX_SESSION_TIMEOUT="${S1_SANDBOX_SESSION_TIMEOUT:-60}"
_uint "$S1_SANDBOX_SESSION_TIMEOUT" && [ "$S1_SANDBOX_SESSION_TIMEOUT" -ge 1 ] \
  || { echo "s1_jail: S1_SANDBOX_SESSION_TIMEOUT='$S1_SANDBOX_SESSION_TIMEOUT' must be a positive integer" >&2; exit 2; }
awk -v t="$TIMEOUT" -v h="$S1_SANDBOX_HTTP_TIMEOUT" 'BEGIN{exit !(t+0 > h+0)}' \
  || { echo "s1_jail: --timeout $TIMEOUT (per question) is not longer than S1_SANDBOX_HTTP_TIMEOUT=$S1_SANDBOX_HTTP_TIMEOUT: not one sandbox cell could finish inside the question's budget" >&2; exit 2; }
echo "[s1_jail] sandbox timeouts (patch 0008): exec=${S1_SANDBOX_EXEC_TIMEOUT}s http=${S1_SANDBOX_HTTP_TIMEOUT}s session=${S1_SANDBOX_SESSION_TIMEOUT}s; question budget ${TIMEOUT}s"

# Addresses. The meter and the proxy are reached on the bridge address; the port and the path of the endpoint
# are those of OPENAI_BASE_URL (which names the meter), the port of the proxy that of HTTPS_PROXY.
BIND=$PROXY_SANDBOX_BIND
_hostport=${OPENAI_BASE_URL#*://}; _hostport=${_hostport%%/*}; MP=${_hostport##*:}
_path=${OPENAI_BASE_URL#*://}; case "$_path" in */*) _path="/${_path#*/}";; *) _path="";; esac; _path=${_path%/}
_pp=${HTTPS_PROXY%/}; PP=${_pp##*:}
_uint "$MP" && _uint "$PP" || { echo "s1_jail: OPENAI_BASE_URL and HTTPS_PROXY must carry explicit ports (the meter and the proxy of this run)" >&2; exit 2; }
S1=${AGENT_DIR:-$COMPARE_AGENTS_DIR/s1_nexusagent}
VENV=${AGENT_VENV:-$S1/.venv}
SITE=${S1_SANDBOX_SITE:-$COMPARE_WORK/services/s1_nexusagent/sandbox-site}
SIDECAR_IMAGE=${SIDECAR_IMAGE:?set SIDECAR_IMAGE to the egress-control sidecar image built by Harbor (see compare/metering/README.md)}
SANDBOX_IMAGE=${S1_SANDBOX_IMAGE:-ghcr.io/agent-infra/sandbox:latest}
GOST_CONFIG=${GOST_CONFIG:-$COMPARE_REPO/compare/metering/harbor_gost_nosniff.yaml}
# The runner uses the sandbox image too, entrypoint overridden: the agent's environment imports rdkit, which needs
# X libraries (libXrender.so.1, ...) that python:3.12-slim lacks; the sandbox image (Ubuntu 22.04) has them.
RUN_IMAGE=$SANDBOX_IMAGE
# The interpreter behind the agent's environment (a uv or pyenv installation outside the environment folder) is
# mounted read-only at its own path, so the environment's python resolves inside the runner container.
PYHOME=${S1_PYTHON_HOME:-$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")}
PROXY="http://$BIND:$PP"; NOPROXY="localhost,127.0.0.1,$BIND"; METER_API="http://$BIND:$MP$_path"
for img in "$SIDECAR_IMAGE" "$SANDBOX_IMAGE" "$RUN_IMAGE"; do
  docker image inspect "$img" >/dev/null 2>&1 || { echo "s1_jail: image $img not local; refusing to pull (build or pull it first, see NOTES.md)" >&2; exit 2; }; done
test -d "$S1/workflow" || { echo "s1_jail: no patched S1-NexusAgent checkout at $S1 (python -m compare sota setup s1_nexusagent)" >&2; exit 5; }
test -x "$VENV/bin/python" || { echo "s1_jail: no interpreter at $VENV/bin/python" >&2; exit 5; }
test -f "$GOST_CONFIG" || { echo "s1_jail: the sidecar's gost configuration $GOST_CONFIG is missing" >&2; exit 5; }
test -f "$SITE/py310/.complete" && test -f "$SITE/boot/sitecustomize.py" || { echo "s1_jail: tool layer $SITE incomplete (sandbox_site/build_sandbox_site.sh)" >&2; exit 5; }
test -z "$(find "$S1/workflow" -not -perm -o=r -not -path '*/__pycache__*' | head -1)" \
  || { echo "s1_jail: $S1/workflow has files the sandbox user cannot read (chmod -R o+rX)" >&2; exit 5; }
# The patches whose semantics this file relies on must actually be IN the checkout it mounts, or the search mode
# and the timeouts above are words in a record with nothing behind them.
grep -q 'S1_REASONING_EFFORT' "$S1/workflow/__init__.py" \
  || { echo "s1_jail: patch 0005 (reasoning effort) is not applied to $S1" >&2; exit 5; }
grep -q '_env_flag("NEXUS_UPSTREAM_SEARCH")' "$S1/workflow/tools/normal.py" \
  || { echo "s1_jail: $S1/workflow/tools/normal.py does not carry patch 0007 -- there, NEXUS_UPSTREAM_SEARCH=0 would select TAVILY" >&2; exit 5; }
for _k in S1_SANDBOX_EXEC_TIMEOUT S1_SANDBOX_HTTP_TIMEOUT S1_SANDBOX_SESSION_TIMEOUT; do
  grep -q "\"$_k\"" "$S1/workflow/codeact_remote.py" \
    || { echo "s1_jail: $S1/workflow/codeact_remote.py does not read $_k -- patch 0008 is not applied and the setting would be inert" >&2; exit 5; }; done
grep -q 'patch 0009' "$S1/workflow/nodes/execute.py" \
  || { echo "s1_jail: patch 0009 (tool-call content in the execute result) is not applied; without it a record whose last assistant turn is a tool call ends without an answer" >&2; exit 5; }
grep -q 'patch 0010' "$S1/workflow/nodes/models.py" \
  || { echo "s1_jail: patch 0010 (600 s client timeout of the executor, supervisor and reflection models) is not applied" >&2; exit 5; }

# ---------------------------------------------------------------- biomni_eval1: the task's official setting
LAKE_MOUNT=(); QARGS=(); PREFIX_TASKS="$COMPARE_WORK/tasks/$BENCH"
if [ "$BENCH" = biomni_eval1 ]; then
  LAKE=${BIOMNI_LAKE_DIR:-$COMPARE_WORK/datasets/biomni_data_lake}
  python3 "$COMPARE_REPO/benchmarks/biomni_eval1/tools/biomni_lake.py" check "$LAKE" \
    || { echo "s1_jail: the E1 data lake at $LAKE is incomplete (benchmarks/biomni_eval1/tools/biomni_lake.py download $LAKE)" >&2; exit 5; }
  test -z "$(find "$LAKE" -maxdepth 1 \( -type f -not -perm -o=r \) -o \( -type d -not -perm -o=rx \) | head -1)" \
    || { echo "s1_jail: $LAKE has files the sandbox user cannot read (chmod -R o+rX)" >&2; exit 5; }
  LAKE_MOUNT=(-v "$(readlink -f "$LAKE"):/data/biomni_data/data_lake:ro")
  BIOMNI_TASKS=${S1_BIOMNI_TASKS:-$COMPARE_WORK/tasks/biomni_eval1_datalake}
  test -d "$BIOMNI_TASKS" \
    || { echo "s1_jail: no task set of the official setting at $BIOMNI_TASKS (benchmarks/biomni_eval1/README.md: emit with --prompt-form v1, then tools/make_datalake_tasks.py)" >&2; exit 5; }
  QARGS=(--instructions-from "$BIOMNI_TASKS"); PREFIX_TASKS=$BIOMNI_TASKS
  echo "[s1_jail] biomni_eval1: data lake $LAKE read-only at /data/biomni_data/data_lake; questions from $BIOMNI_TASKS"
fi

# ---------------------------------------------------------------- ids and questions
IDS=$(python3 "$HERE/s1_jail_inputs.py" ids "$IDS_FILE") || { echo "s1_jail: could not read ids from $IDS_FILE" >&2; exit 5; }
STAGE="${RUN%/}.stage"                       # gold-bearing input: a SIBLING of the run directory, never mounted
mkdir -p "$RUN/out" "$RUN/logs" "$STAGE" && chmod 700 "$STAGE" || exit 5
if [ -z "$QSRC" ]; then
  # The question the coding agent is asked, built from the benchmark folder by the same emit path, plus the
  # final-line `ANSWER: <...>` instruction (build_questions.py). The file carries gold and stays in $STAGE.
  # COMPARE_PYTHON names an interpreter that can load the benchmark folder (its dataset adapter needs pandas).
  QSRC="$STAGE/questions.jsonl"
  "${COMPARE_PYTHON:-python3}" "$HERE/build_questions.py" "$BENCH" --only "$IDS" --out "$QSRC" ${QARGS[@]+"${QARGS[@]}"} \
    || { echo "s1_jail: could not build the question file for $BENCH" >&2; exit 5; }
  chmod 600 "$QSRC"
fi
case "$(readlink -f "$QSRC")" in "$(readlink -f "$RUN")"/*) echo "s1_jail: the question file $QSRC is inside the mounted run directory $RUN" >&2; exit 5;; esac
if [ "$BENCH" = biomni_eval1 ]; then
  python3 "$HERE/s1_jail_inputs.py" prefix "$QSRC" "$IDS" "$PREFIX_TASKS" "$BENCH" \
    || { echo "s1_jail: a question differs from the instruction of the emitted task" >&2; exit 5; }
  python3 -c 'import json,sys; bad=[d["id"] for d in map(json.loads, filter(str.strip, open(sys.argv[1]))) if "/data/biomni_data/data_lake" not in d["question"]]; sys.exit("s1_jail: %d question(s) do not name the data lake (not the official setting): %s" % (len(bad), bad[:5]) if bad else 0)' "$QSRC" || exit 5
fi
python3 "$HERE/s1_jail_inputs.py" strip "$QSRC" "$RUN/questions.nogold.jsonl" || exit 5
# STRIPPING THE QUESTIONS IS NOT ENOUGH IF THE UNSTRIPPED FILE IS INSIDE THE MOUNT: refuse to start if anything
# directly under $RUN carries a gold-bearing field. Top level only, because that is where a source file lands;
# out/ and logs/ are the run's own writes.
python3 "$HERE/s1_jail_inputs.py" goldcheck "$RUN" "$RUN/questions.nogold.jsonl" || exit 5

stamp() {               # stamp pre|post <sidecar.json> <id> <t0_epoch> [<runner_rc>]
  JS_MODE=$1 JS_OUT=$2 JS_ID=$3 JS_T0=$4 JS_RC=${5:-} JS_RECORD="$RUN/out/$3.json" \
  JS_SC="${SC:-}" JS_SBX="${SBX:-}" JS_TIMEOUT="$TIMEOUT" JS_DRY="$DRYRUN" \
  JS_SEARCH_ENV="$NEXUS_UPSTREAM_SEARCH" JS_SEARCH_MODE="$UPSTREAM_SEARCH_MODE" JS_TAVILY_FWD="$TAVILY_FWD" \
  JS_EXCLUDE_SANDBOX="${EXCLUDE_SBX_ENV:+${S1_SEARCH_EXCLUDE_DOMAINS:-}}" \
  JS_EXEC="$S1_SANDBOX_EXEC_TIMEOUT" JS_HTTP="$S1_SANDBOX_HTTP_TIMEOUT" JS_SESS="$S1_SANDBOX_SESSION_TIMEOUT" \
  python3 "$HERE/s1_jail_stamp.py"
}

SC=""; SBX=""
teardown() {
  [ -n "$SBX" ] && docker rm -f "$SBX" >/dev/null 2>&1
  [ -n "$SC" ] && docker rm -f "$SC" >/dev/null 2>&1
  SBX=""; SC=""
  [ -n "${REAPER:-}" ] && kill "$REAPER" 2>/dev/null
  return 0
}
# A TERM MUST ACTUALLY END THIS SCRIPT, AND BASH DEFERS TRAPS UNTIL THE FOREGROUND COMMAND RETURNS. With the
# runner's `docker run` in the foreground, a TERM sent to the process group leaves the script alive and the
# containers running and writing; a following KILL ends the script and leaves all three containers behind. So
# runner() below waits on a background `docker run`, which is interruptible.
trap 'teardown' EXIT
trap 'teardown; exit 143' INT TERM

# The reaper covers what no trap can: `kill -KILL`. It runs in its OWN session, so a group kill does not reach
# it, and it removes the jail's containers by RECORDED ID -- never by a name pattern: the runner (started with
# --rm and no name) through the sidecar it joined, then the sandbox and the sidecar. It exits once they are gone.
start_reaper() {
  setsid sh -c '
    while kill -0 '"$$"' 2>/dev/null; do sleep 3; done
    sleep 2
    for c in $(docker ps -q --no-trunc 2>/dev/null); do
      [ "$(docker inspect -f "{{.HostConfig.NetworkMode}}" "$c" 2>/dev/null)" = "container:'"$SC"'" ] && docker rm -f "$c" >/dev/null 2>&1
    done
    for c in '"$SBX $SC"'; do [ -n "$c" ] && docker rm -f "$c" >/dev/null 2>&1; done
  ' </dev/null >/dev/null 2>&1 &
  REAPER=$!
}

start_jail() {
  SC=$(docker run -d --pull=never --init \
        -v "$GOST_CONFIG:/opt/egress-sidecar/gost.yaml:ro" \
        --cap-add NET_ADMIN --cap-add NET_RAW --entrypoint /opt/egress-sidecar/entrypoint.sh \
        -e EGRESS_CONTROL_INITIAL_NETWORK_MODE=allowlist \
        -e EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS="$BIND:$MP $BIND:$PP" \
        "$SIDECAR_IMAGE") || return 3
  echo "$(date +%FT%T) sidecar $SC" >> "$RUN/logs/containers.log"
  local ok=no
  for _ in $(seq 1 30); do docker exec "$SC" test -f /tmp/harbor-docker-egress-control-sidecar.ready 2>/dev/null && { ok=yes; break; }; sleep 1; done
  [ "$ok" = yes ] || { echo "[s1_jail] sidecar not ready" >&2; return 3; }
  SBX=$(docker run -d --pull=never --network "container:$SC" --shm-size 2g --memory 4g --cpus 2 \
        -e WORKSPACE=/home/gem -e TZ=Asia/Shanghai \
        -e HTTP_PROXY="$PROXY" -e HTTPS_PROXY="$PROXY" -e http_proxy="$PROXY" -e https_proxy="$PROXY" -e PROXY_SERVER="$PROXY" \
        -e NO_PROXY="$NOPROXY" -e no_proxy="$NOPROXY" -e PYTHONPATH=/opt/s1-site/boot \
        -e DEEPSEEK_BASE_URL="$METER_API" -e OPENAI_BASE_URL="$METER_API" \
        -e DEEPSEEK_V3_MODEL="$BACKBONE_MODEL" -e DEEPSEEK_V3_2_MODEL="$BACKBONE_MODEL" -e SEARCH_MODEL="$BACKBONE_MODEL" \
        -e DEEPSEEK_API_KEY -e EMBEDDING_API_KEY=dummy-not-used -e OPENAI_API_KEY=dummy-not-used \
        -e NEXUS_UPSTREAM_SEARCH="$NEXUS_UPSTREAM_SEARCH" ${TAVILY_ENV:+-e TAVILY_API_KEY} -e S1_REASONING_EFFORT=medium ${MP_API_KEY:+-e MP_API_KEY} \
        -e S1_SANDBOX_EXEC_TIMEOUT="$S1_SANDBOX_EXEC_TIMEOUT" -e S1_SANDBOX_HTTP_TIMEOUT="$S1_SANDBOX_HTTP_TIMEOUT" \
        -e S1_SANDBOX_SESSION_TIMEOUT="$S1_SANDBOX_SESSION_TIMEOUT" \
        ${EXCLUDE_SBX_ENV:+-e S1_SEARCH_EXCLUDE_DOMAINS} \
        -v "$S1/workflow:/opt/s1/workflow:ro" -v "$SITE:/opt/s1-site:ro" ${LAKE_MOUNT[@]+"${LAKE_MOUNT[@]}"} \
        "$SANDBOX_IMAGE") || return 3
  echo "$(date +%FT%T) sandbox $SBX" >> "$RUN/logs/containers.log"
  ok=no
  for _ in $(seq 1 180); do docker exec "$SBX" curl -sf -o /dev/null http://localhost:8080/v1/sandbox 2>/dev/null && { ok=yes; break; }; sleep 1; done
  [ "$ok" = yes ] || { echo "[s1_jail] sandbox API not ready" >&2; docker logs "$SBX" 2>&1 | tail -5 >&2; return 3; }
  docker exec -u root "$SBX" sh -c 'mkdir -p /home/work /workspace && chown gem:gem /home/work /workspace' || return 3
}

runner() {  # runner <id> <executable> [args...]: the agent's runner in the jail, or another command in the same container shape
  local id=$1 exe=$2; shift 2
  local log="$RUN/logs/nexus_agent.$id.log"; : > "$log"
  local venv_mount=(); case "$VENV/" in "$S1"/*) ;; *) venv_mount=(-v "$VENV:$VENV:ro");; esac
  docker run --rm --pull=never --network "container:$SC" --user "$(id -u):$(id -g)" \
    -v "$S1:$S1:ro" -v "$log:$S1/nexus_agent.log" ${venv_mount[@]+"${venv_mount[@]}"} -v "$PYHOME:$PYHOME:ro" -v "$HERE:$HERE:ro" -v "$RUN:$RUN" -w "$S1" \
    -e HOME="$RUN" -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    -e SANDBOX_URL=http://127.0.0.1:8080 -e S1_JAIL_SANDBOX_ID="$SBX" -e S1_JAIL_SIDECAR_ID="$SC" \
    -e SANDBOX_PROXY_URL="$PROXY" -e SANDBOX_METER_URL="http://$BIND:$MP" \
    -e HTTP_PROXY="$PROXY" -e HTTPS_PROXY="$PROXY" -e NO_PROXY="$NOPROXY" -e no_proxy="$NOPROXY" \
    -e OPENAI_BASE_URL="$METER_API" -e DEEPSEEK_BASE_URL="$METER_API" -e METER="http://$BIND:$MP" \
    -e OPENAI_API_KEY -e DEEPSEEK_API_KEY -e DEEPSEEK_V3_MODEL -e DEEPSEEK_V3_2_MODEL -e SEARCH_MODEL \
    -e EMBEDDING_API_KEY -e NEXUS_UPSTREAM_SEARCH="$NEXUS_UPSTREAM_SEARCH" -e S1_REASONING_EFFORT=medium -e PROBE_DIR="$RUN" \
    -e S1_SANDBOX_EXEC_TIMEOUT="$S1_SANDBOX_EXEC_TIMEOUT" -e S1_SANDBOX_HTTP_TIMEOUT="$S1_SANDBOX_HTTP_TIMEOUT" \
    -e S1_SANDBOX_SESSION_TIMEOUT="$S1_SANDBOX_SESSION_TIMEOUT" \
    ${S1_SEARCH_EXCLUDE_DOMAINS+-e S1_SEARCH_EXCLUDE_DOMAINS} ${S1_VERIFY_HIDDEN_PATHS+-e S1_VERIFY_HIDDEN_PATHS} \
    --entrypoint "$exe" "$RUN_IMAGE" "$@" &
  local drun=$!
  wait "$drun"   # interruptible, so the TERM handler above fires at once instead of after the run
}

preflight_done=no; n_would_run=0
for id in ${IDS//,/ }; do
  if [ "$VERIFY" = 0 ] && [ -f "$RUN/out/$id.json" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='ok' else 1)" "$RUN/out/$id.json"; then
    echo "[s1_jail] $id: ok record exists, skipped"; continue; fi
  t0=$(date +%s)
  if [ "$DRYRUN" = 1 ]; then
    stamp pre /dev/stdout "$id" "$t0"
    echo "[s1_jail] $id: DRY RUN -- would start sidecar+sandbox and run: $HERE/s1_nexusagent_run.py --questions $RUN/questions.nogold.jsonl --ids $id --output-dir $RUN/out --external-sandbox --answer-file /workspace/answer.json --timeout $TIMEOUT --resume"
    n_would_run=$((n_would_run + 1)); continue
  fi
  stamp pre "$RUN/logs/jail.$id.json" "$id" "$t0"
  start_jail || { teardown; echo "[s1_jail] $id: jail failed to start" >&2; exit 3; }
  start_reaper   # after the ids exist; covers kill -KILL, which no trap can
  if [ "$preflight_done" = no ]; then
    docker exec -u gem -w /home/gem "$SBX" /usr/bin/python3.10 -c "import workflow.tools.tools_config as c; from workflow.tools import tools; print('s1-tools-ok', len(tools), (c.DEEPSEEK_CHAT.reasoning or {}).get('effort'))" \
      2>&1 | tail -1 | tee -a "$RUN/logs/preflight.log" | grep -q s1-tools-ok || { teardown; echo "[s1_jail] tool layer does not import in the sandbox" >&2; exit 5; }
    preflight_done=yes
  fi
  if [ "$VERIFY" = 1 ]; then
    S1_VERIFY_HIDDEN_PATHS="${S1_VERIFY_HIDDEN_PATHS:-$STAGE:$COMPARE_REPO/benchmarks:$COMPARE_WORK/tasks:$COMPARE_WORK/instances:$COMPARE_WORK/datasets}" \
    runner verify "$VENV/bin/python" "$HERE/s1_jail_verify.py" "$SBX" "$SC" | tee -a "$RUN/logs/verify.log"
    echo "--- inside the sandbox ---" | tee -a "$RUN/logs/verify.log"
    docker exec -i -u gem "$SBX" /usr/bin/python3.10 - "$BIND" "$MP" "$PP" "$COMPARE_WORK" < "$HERE/s1_jail_verify_sandbox.py" 2>&1 | tee -a "$RUN/logs/verify.log"
    echo "--- host view ---" | tee -a "$RUN/logs/verify.log"
    echo "published ports: sidecar [$(docker port "$SC" | tr '\n' ' ')] sandbox [$(docker port "$SBX" | tr '\n' ' ')]" | tee -a "$RUN/logs/verify.log"
    teardown; continue
  fi
  runner "$id" "$VENV/bin/python" "$HERE/s1_nexusagent_run.py" --questions "$RUN/questions.nogold.jsonl" --ids "$id" \
    --output-dir "$RUN/out" --external-sandbox --answer-file /workspace/answer.json --timeout "$TIMEOUT" --resume \
    >> "$RUN/logs/runner.$id.out" 2>&1
  rc=$?
  stamp post "$RUN/logs/jail.$id.json" "$id" "$t0" "$rc"   # before teardown clears the container ids
  teardown
  echo "[s1_jail] $id: runner exit $rc in $(( $(date +%s) - t0 ))s"
done
[ "$DRYRUN" = 1 ] && echo "[s1_jail] dry run: $n_would_run id(s) would run; no container was started"
exit 0
