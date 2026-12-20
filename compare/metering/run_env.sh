#!/usr/bin/env bash
# Environment for a run of a purpose-built agent, with the network policy taken FROM THE BENCHMARK'S
# POLICY rather than from whoever types the command.
#
#     source run_env.sh <slug>
#
# WHY THIS EXISTS. A search backend may read its list of allowed domains from the environment and
# treat EMPTY AS UNRESTRICTED, which is correct on an open_web benchmark and a leak on any other:
# a planner that is free to search will search for the benchmark's own question text. A default that
# fails OPEN has to be closed by the caller every single time, and a caller who forgets leaves no
# trace in the result. Reading the policy removes the chance to forget.
#
# Sets (exported): SEARCH_ALLOWED_DOMAINS from the benchmark's web_mode and tool_hosts, and, when a
# numbered pool TAVILY_API_KEY_1..N is defined, TAVILY_API_KEY / TAVILY_KEY_INDEX / TAVILY_KEY_COUNT.
# It reads no credentials file: the model endpoint (OPENAI_BASE_URL, OPENAI_API_KEY) and the search
# keys come from the caller's environment. Variables that only one agent reads (its own names for
# the endpoint, the key or the model) are set by that agent's recipe, not here.
set -a
_slug="${1:?usage: source run_env.sh <benchmark-slug>}"
# shellcheck source=../env.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../env.sh"
_pol="$COMPARE_REPO/benchmarks/$_slug/run_policy.json"
[ -f "$_pol" ] || { echo "no run_policy.json for $_slug" >&2; return 1; }

_web=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('web_mode') or '')" "$_pol")
_hosts=$(python3 -c "import json,sys;print(','.join(json.load(open(sys.argv[1])).get('tool_hosts') or []))" "$_pol")

case "$_web" in
  open_web)
    SEARCH_ALLOWED_DOMAINS=""          # unrestricted IS the task here
    echo "  [$_slug] web_mode=open_web -> search unrestricted" ;;
  *)
    if [ -z "$_hosts" ]; then
      # No hosts and not open_web: the only faithful setting is a list that matches nothing.
      # Leaving it empty would mean UNRESTRICTED, which is the opposite of what is wanted.
      SEARCH_ALLOWED_DOMAINS="invalid.localdomain"
      echo "  [$_slug] web_mode=$_web, no tool_hosts -> search closed" >&2
    else
      SEARCH_ALLOWED_DOMAINS="$_hosts"
      echo "  [$_slug] web_mode=$_web -> search restricted to $(echo "$_hosts" | tr ',' '\n' | wc -l) host(s)"
    fi ;;
esac

# A POOL OF SEARCH KEYS. Several lines that all assign TAVILY_API_KEY overwrite one another, so only
# the last key is live and an exhausted quota has nowhere to fall back to. A pool is therefore
# numbered: TAVILY_API_KEY_1..N.
#
# Selection is DELIBERATE, not automatic: TAVILY_KEY_INDEX picks one (default 1) and is echoed into
# the run's log so the record says which key produced the searches. A run that needs search healthy
# calls tools/pick_search_key.sh first (it probes the keys in order and prints the first working
# index) and exports TAVILY_KEY_INDEX from it. Nothing here touches the network: sourcing this file
# must stay free, because every run sources it whether or not it searches. Without a numbered pool
# a TAVILY_API_KEY that is already set is left as it is.
TAVILY_KEY_INDEX="${TAVILY_KEY_INDEX:-1}"
TAVILY_KEY_COUNT=0
_tvn=""
while :; do
  _tvn="TAVILY_API_KEY_$((TAVILY_KEY_COUNT + 1))"
  [ -n "${!_tvn:-}" ] || break
  TAVILY_KEY_COUNT=$((TAVILY_KEY_COUNT + 1))
done
if [ "$TAVILY_KEY_COUNT" -gt 0 ]; then
  _tv="TAVILY_API_KEY_${TAVILY_KEY_INDEX}"
  TAVILY_API_KEY="${!_tv:-}"
  if [ -z "$TAVILY_API_KEY" ]; then
    echo "  [$_slug] TAVILY_KEY_INDEX=$TAVILY_KEY_INDEX names no key; $TAVILY_KEY_COUNT are defined" >&2
  fi
  echo "  [$_slug] tavily key $TAVILY_KEY_INDEX of $TAVILY_KEY_COUNT" >&2
fi
set +a
unset _slug _pol _web _hosts _tv _tvn
