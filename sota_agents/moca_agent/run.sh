#!/usr/bin/env bash
# MoCA-Agent: the agent-specific part of one run.
#
#     run.sh --benchmark financemath|multihiertt --ids <ids.json> --out <run folder>
#
# Started by `python -m compare sota run moca_agent <benchmark> --ids ...` inside the metered and
# proxied environment (compare/metering/probe.sh), which provides
#   OPENAI_BASE_URL   the usage meter in front of the model endpoint
#   OPENAI_API_KEY    the endpoint credential
#   HTTPS_PROXY, HTTP_PROXY, NO_PROXY     the egress proxy
#   PROBE_DIR         where the meter writes usage.jsonl
#   AGENT_DIR         the patched clone ($COMPARE_AGENTS_DIR/moca_agent)
#   AGENT_VENV        its Python environment
# and the variables of compare/env.sh (BACKBONE_MODEL, DOCKER_BRIDGE_IP, COMPARE_WORK).
#
# financemath (sandbox: host)  the upstream command of docs/datasets.md on the validation split.
# multihiertt (sandbox: sidecar)  the same command on a gold-free subset file, inside Harbor's
#   egress-control sidecar. MoCA writes the model's Python to a temporary file and executes it
#   with the clone root as working directory; its only guard is an import whitelist that one line
#   of Python undoes, and open() is never removed. On the host that code can read the development
#   split with its answers and the results file with gold_answer per finished sample. Inside the
#   sidecar the network namespace is owned below the process and the filesystem is only what the
#   mounts name.
#
# Operating point (both benchmarks): the flags of upstream docs/datasets.md, i.e. no
# --percent_normalize and --eval_protocol default; LLM_BACKEND=vllm (an OpenAI-compatible client,
# chat completions); VLLM_DISABLE_CHAT_TEMPLATE_KWARGS=1; temperature omitted (patch 0001);
# reasoning effort medium on every call (patch 0002). Workers: 8 on financemath, 4 on multihiertt
# (MOCA_WORKERS overrides; items are independent, so the number does not change answers).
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
[ -n "$SLUG" ] && [ -n "$IDS" ] && [ -n "$OUT" ] || { echo "usage: run.sh --benchmark <slug> --ids <ids.json> --out <run folder>" >&2; exit 2; }
: "${AGENT_DIR:?AGENT_DIR (the patched clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
: "${OPENAI_BASE_URL:?OPENAI_BASE_URL is not set: run.sh must be started inside the metered environment}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
PY="$AGENT_VENV/bin/python"
test -x "$PY" || { echo "refusing: $PY is missing"; exit 5; }
test -f "$IDS" || { echo "refusing: missing $IDS"; exit 5; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
cp "$IDS" "$OUT/ids.json"

# What the source says is not what the wire carries. Assert the wire, on the host, without a model
# call: the guard replaces the bound chat.completions.create with a recorder and calls the real
# _request, so it reads the keyword arguments the client WOULD send. Unset, empty and whitespace must
# all come out "medium", an explicit "high" must survive, and temperature must stay off.
"$PY" "$HERE/effort_guard.py" "$AGENT_DIR" \
  || { echo "refusing: the effort guard failed: reasoning_effort is not pinned in $AGENT_DIR (is the patch series applied?)"; exit 5; }

case "$SLUG" in
# ---------------------------------------------------------------------------------- financemath
financemath)
  WORKERS=${MOCA_WORKERS:-8}
  DATA=data/raw/financemath/validation.json
  test -f "$AGENT_DIR/$DATA" || { echo "refusing: missing $AGENT_DIR/$DATA (see NOTES.md, 'Data to prepare')"; exit 5; }
  test ! -e "$OUT/financemath.jsonl" || { echo "refusing: $OUT/financemath.jsonl exists (use a new --out)"; exit 3; }
  # mocafin.evaluate has no id selector: the ids must be all rows of the file, or its first k.
  SEL=$(python3 "$HERE/check_ids_financemath.py" "$IDS" "$AGENT_DIR/$DATA") || exit 5
  export PYTHONUNBUFFERED=1
  export LLM_BACKEND=vllm VLLM_BASE_URL="$OPENAI_BASE_URL" VLLM_API_KEY="$OPENAI_API_KEY"
  export VLLM_MODEL_NAME="$BACKBONE_MODEL" VLLM_DISABLE_CHAT_TEMPLATE_KWARGS=1 MOCAFIN_OMIT_TEMPERATURE=1
  export MOCAFIN_REASONING_EFFORT=medium
  cd "$AGENT_DIR" || exit 5
  # shellcheck disable=SC2086
  "$PY" -m mocafin.evaluate --dataset financemath --data_path "$DATA" \
        --output "$OUT/financemath.jsonl" --workers "$WORKERS" $SEL
  rc=$?
  ;;

# ---------------------------------------------------------------------------------- multihiertt
multihiertt)
  WORKERS=${MOCA_WORKERS:-4}
  SENTINEL=__GOLD_WITHHELD__
  DEV=$AGENT_DIR/data/raw/multihiertt/dev.json
  INSTANCES=$COMPARE_WORK/instances/multihiertt/_cmp/variables   # written by compare/harness/materialize.py
  SANDBOX="${COMPARE_SANDBOX:-$COMPARE_REPO/compare/metering/harbor_sandbox.sh}"
  for p in "$DEV" "$INSTANCES" "$SANDBOX"; do test -e "$p" || { echo "refusing: missing $p"; exit 5; }; done
  [ "${HARBOR_SANDBOX:-0}" != 1 ] || { echo "refusing: run.sh enters the sidecar itself; start it on the host side of the metered environment"; exit 5; }
  for f in "$OUT/sandbox_home" "$OUT/goldmap.json" "$OUT/multihiertt.rehydrated.jsonl"; do
    test ! -e "$f" || { echo "refusing: $f exists (use a new --out)"; exit 3; }
  done

  # Mounts: four, each a deliberate hole, and the clone's data/ is NOT one of them.
  #   1. $AGENT_DIR/mocafin   :ro  the agent under test (the only code that may run)
  #   2. $AGENT_VENV          :ro  its interpreter and site-packages
  #   3. the CPython install the environment's interpreter links to  :ro
  #   4. $OUT/sandbox_home    :rw  HOME: the gold-free input and the results file
  # The clone is mounted BY SUBDIRECTORY, not at its root, so $AGENT_DIR/data never exists inside the
  # container; the command refuses from inside if it does, before any model call. Only a
  # SUBDIRECTORY of the run folder is mounted, so the real answers ($OUT/goldmap.json) and the
  # meter's records stay outside anything model-written code can read or rewrite.
  BASEPY=$("$PY" -c 'import sys; print(sys.base_prefix)') || exit 5
  HOME_IN=$OUT/sandbox_home
  mkdir -p "$HOME_IN/inputs"
  # The container does not see this folder, so the guard is copied in beside the input and re-run
  # from inside, against the client the container actually mounted.
  cp "$HERE/effort_guard.py" "$HOME_IN/inputs/effort_guard.py" || exit 9

  # The gold-free input: host side, standard library only, no model call.
  python3 -B "$HERE/prepare_multihiertt.py" "$IDS" "$DEV" "$INSTANCES" "$AGENT_DIR/mocafin/data.py" \
          "$HOME_IN/inputs/multihiertt_subset.json" "$OUT/goldmap.json" "$SENTINEL" \
    || { echo "refusing: the gold-free subset was not built"; exit 9; }

  # The agent command. The in-container checks run before any model call, so a broken boundary costs
  # nothing. MoCA's own printed Answer Accuracy inside the container is 0.00% BY CONSTRUCTION (every
  # gold_answer is the sentinel) and means nothing.
  CMD='set -u
test -n "${OPENAI_API_KEY:-}" || { echo "refusing: OPENAI_API_KEY is empty inside the container"; exit 3; }
test -f "$PROBE_DIR/inputs/multihiertt_subset.json" || { echo "refusing: the gold-free subset is not visible inside the container"; exit 3; }
if test -e "'"$AGENT_DIR/data"'"; then echo "refusing: '"$AGENT_DIR/data"' is visible inside the container: gold isolation is broken"; exit 4; fi
export USER=agent LOGNAME=agent PYTHONUNBUFFERED=1
export LLM_BACKEND=vllm VLLM_BASE_URL="$OPENAI_BASE_URL" VLLM_API_KEY="$OPENAI_API_KEY"
export VLLM_MODEL_NAME='"$BACKBONE_MODEL"' VLLM_DISABLE_CHAT_TEMPLATE_KWARGS=1 MOCAFIN_OMIT_TEMPERATURE=1
# Stated explicitly; patch 0002 sends the same "medium" if this were unset or empty.
export MOCAFIN_REASONING_EFFORT=medium
export BACKBONE_MODEL='"$BACKBONE_MODEL"'
cd "'"$AGENT_DIR"'" || { echo "refusing: the clone root is not reachable inside the container"; exit 5; }
"'"$PY"'" "$PROBE_DIR/inputs/effort_guard.py" "'"$AGENT_DIR"'" \
  || { echo "refusing: reasoning_effort is not pinned in the client visible inside the container"; exit 6; }
"'"$PY"'" -m mocafin.evaluate --dataset multihiertt --data_path "$PROBE_DIR/inputs/multihiertt_subset.json" --output "$PROBE_DIR/multihiertt.jsonl" --workers '"$WORKERS"' --no_resume'

  # Enter the sidecar. Its allowlist holds exactly this run's meter and proxy, as IP:PORT, never the
  # bare bridge address: the sidecar redirects every outbound TCP connection, and a bare address
  # would admit every other service the host binds on all interfaces. NO_PROXY must name the bridge
  # address, or a proxy-aware client sends the meter request to the egress proxy, which refuses it.
  # The meter and the proxy must listen on $DOCKER_BRIDGE_IP for this recipe.
  to_bridge() { printf '%s' "${1/127.0.0.1/$DOCKER_BRIDGE_IP}" | sed "s#//localhost#//$DOCKER_BRIDGE_IP#"; }
  hostport() { printf '%s' "$1" | sed -E 's#^[a-z]+://##; s#/.*$##'; }
  S_BASE=$(to_bridge "$OPENAI_BASE_URL"); S_PROXY=$(to_bridge "${HTTPS_PROXY:?HTTPS_PROXY is not set}")
  OPENAI_BASE_URL="$S_BASE" HTTPS_PROXY="$S_PROXY" HTTP_PROXY="$S_PROXY" \
  NO_PROXY="localhost,127.0.0.1,$DOCKER_BRIDGE_IP" PROBE_DIR="$HOME_IN" HARBOR_SANDBOX=1 \
  bash "$SANDBOX" --allow "$(hostport "$S_BASE"),$(hostport "$S_PROXY")" --name "multihiertt_$(basename "$OUT")" \
       --mount "$AGENT_DIR/mocafin:$AGENT_DIR/mocafin:ro" --mount "$AGENT_VENV:$AGENT_VENV:ro" \
       --mount "$BASEPY:$BASEPY:ro" --mount "$HOME_IN:$HOME_IN" \
       -- bash -c "$CMD"
  rc=$?
  echo "agent command exit $rc"

  # Put the real gold back, on the host, afterwards: MoCA's own verdict is recomputed with the
  # clone's own answers_match. score.py takes the rehydrated file.
  RAW=$HOME_IN/multihiertt.jsonl
  if test -f "$RAW"; then
    "$PY" -B "$HERE/rehydrate_multihiertt.py" "$AGENT_DIR" "$RAW" "$OUT/goldmap.json" \
          "$OUT/multihiertt.rehydrated.jsonl" "$OUT/moca_own_metrics.json" || rc=10
  else
    echo "[rehydrate] no results file at $RAW: nothing to rehydrate"
  fi
  ;;

*) echo "run.sh: moca_agent runs financemath and multihiertt, not '$SLUG'" >&2; exit 2;;
esac

# The pin, proven from the meter's records and not from the source: anything other than "medium" on
# any call means the run is not at the operating point of the comparison.
if [ -n "${PROBE_DIR:-}" ]; then
  python3 "$HERE/effort_audit.py" "$PROBE_DIR/usage.jsonl" "$OUT/effort_audit.json" \
    || echo "[effort] WARNING: not every call of this run carried reasoning_effort=medium"
fi
exit "$rc"
