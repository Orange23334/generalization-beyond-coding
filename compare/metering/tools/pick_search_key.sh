#!/usr/bin/env bash
# Optional tool: pick a live key from a numbered pool of Tavily keys and print its index.
#
#     idx=$(compare/metering/tools/pick_search_key.sh) && export TAVILY_KEY_INDEX=$idx
#
# The pool is TAVILY_API_KEY_1..N in the caller's environment (this script reads no file). Sourcing
# run_env.sh stays free of network calls, because every run sources it and most never search; a run
# that needs search healthy calls this first, so that it knows before it spends an hour that the key
# it is about to use still has quota.
#
# Cost: one Tavily credit per key tried, and it stops at the first that answers. Prints the index on
# stdout and a human line on stderr; exits 3 if no key answers, so a run can refuse to start rather
# than run with search silently dead.
set -uo pipefail

n=0
while :; do
  v="TAVILY_API_KEY_$((n + 1))"
  [ -n "${!v:-}" ] || break
  n=$((n + 1))
done
[ "$n" -gt 0 ] || { echo "no TAVILY_API_KEY_<n> defined" >&2; exit 3; }

start=${TAVILY_KEY_INDEX:-1}
for off in $(seq 0 $((n - 1))); do
  i=$(( (start - 1 + off) % n + 1 ))
  v="TAVILY_API_KEY_$i"
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 25 \
    -X POST https://api.tavily.com/search \
    -H 'Content-Type: application/json' \
    -d "{\"api_key\":\"${!v}\",\"query\":\"ping\",\"max_results\":1}" 2>/dev/null)
  case "$code" in
    200) echo "  tavily key $i of $n: OK" >&2; echo "$i"; exit 0 ;;
    432|429) echo "  tavily key $i of $n: quota/rate ($code), trying next" >&2 ;;
    401|403) echo "  tavily key $i of $n: rejected ($code), trying next" >&2 ;;
    *)       echo "  tavily key $i of $n: HTTP $code, trying next" >&2 ;;
  esac
done
echo "no Tavily key answered 200 (tried $n)" >&2
exit 3
