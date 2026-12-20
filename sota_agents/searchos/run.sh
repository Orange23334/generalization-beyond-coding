#!/usr/bin/env bash
# Run SearchOS on GISA questions, inside the sandbox.
#
#     run.sh --benchmark gisa --ids <ids.json> --out <run dir>
#
# Started INSIDE the metered and proxied sandbox (compare/metering/probe.sh with HARBOR_SANDBOX=1 and the
# image of sandbox_image/Dockerfile as RUN_IMAGE), after prepare.sh has prepared <run dir> on the host and
# the mounts of <run dir>/mounts.txt were handed to the sandbox. The sandbox provides OPENAI_BASE_URL (the
# usage meter), OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY and SERPER_API_KEY; every other setting
# (AGENT_DIR, AGENT_VENV, BACKBONE_MODEL, SMALL_MODEL, the switches) comes from <run dir>/inputs/env.sh.
#
# All questions of <ids.json> run in this one sandbox, one after the other (--concurrency 1), in the
# order of the file. The agent sees no gold: the question file is sanitised and the gold folder holds
# empty stubs (see prepare.sh). --no-column-hints is passed because SearchOS's eval runner
# otherwise shows five rows of the gold table to a model and appends the resulting per-column format
# hints TO THE AGENT'S TASK TEXT; that is on by default upstream.
#
# Model roles. Every SearchOS role resolves through settings.roles -> settings.profiles. SF_PROFILES,
# built by searchos_sf_profiles.py, repoints every builtin profile at the usage meter: the four roles
# upstream runs on its small model (extraction, alias_resolver, skill_runtime, synthesis) on SMALL_MODEL,
# the other seven on BACKBONE_MODEL, all through the Responses API, without temperature, at reasoning
# effort medium. No role may fall back to another vendor: the generator refuses if any role is unbound
# or bound to a profile it did not emit, and the map is re-derived here through the live settings and
# compared with the map recorded before the run.
set -euo pipefail
BENCH=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids)       IDS=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$BENCH" = gisa ] || { echo "run.sh: this recipe runs gisa only (got '$BENCH')" >&2; exit 2; }
[ -n "$IDS" ] && [ -n "$OUT" ] || { echo "usage: run.sh --benchmark gisa --ids <ids.json> --out <dir>" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Settings written by prepare.sh on the host. Inside the sandbox only the run directory, the clone and
# this folder are visible, and the sandbox forwards only the endpoint, the proxy and the search key.
[ -f "$OUT/inputs/env.sh" ] || { echo "refusing: $OUT/inputs/env.sh is missing; run prepare.sh on the host first" >&2; exit 5; }
# shellcheck source=/dev/null
. "$OUT/inputs/env.sh"
: "${AGENT_DIR:?AGENT_DIR (the patched SearchOS clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the clone) is not set}"
: "${BACKBONE_MODEL:?BACKBONE_MODEL is not set}"
: "${SMALL_MODEL:?SMALL_MODEL is not set}"
C=$AGENT_DIR
[ "${HARBOR_SANDBOX:-0}" = 1 ] || { echo "refusing: not inside the sandbox (HARBOR_SANDBOX=1). SearchOS executes model-written Python, and the gold masks exist only as sandbox mounts." >&2; exit 2; }
test -s "$OUT/inputs/gisa_probe.jsonl" && test -s "$OUT/inputs/role_map.json" && test -s "$OUT/ids.json" \
  || { echo "refusing: $OUT was not prepared by prepare.sh" >&2; exit 5; }
test ! -e "$OUT/out" || { echo "refusing: $OUT/out exists. SearchOS's eval runner resumes every <id>/eval_result.json it finds; use a new run directory." >&2; exit 3; }
# The ids of this invocation must be the ids the run directory was prepared for.
GISA_IDS=$("$AGENT_VENV/bin/python" - "$IDS" "$OUT/ids.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); rec = json.load(open(sys.argv[2]))
ids = [int(i) for i in (d["ids"] if isinstance(d, dict) else d)]
if ids != rec["harbor_indices"]:
    sys.exit("refusing: --ids differs from the ids this run directory was prepared for")
print(",".join(rec["gisa_ids"]))
PY
) || exit 3

SEARCH_PROVIDER=${SEARCHOS_SEARCH_PROVIDER:-serper}      # serper is SearchOS's shipped default backend
JINA_POLICY=${SEARCHOS_JINA_KEY:-none}                   # none = the unauthenticated reader | use = JINA_API_KEY
EFFORT=${SEARCHOS_REASONING_EFFORT:-}; EFFORT=${EFFORT:-medium}
unset SF_PROVIDER GISA_LLM_JUDGE 2>/dev/null || true

test -n "${OPENAI_API_KEY:-}" || { echo "refusing: OPENAI_API_KEY is empty inside the sandbox"; exit 3; }
test -n "${OPENAI_BASE_URL:-}" || { echo "refusing: OPENAI_BASE_URL (the usage meter) is empty inside the sandbox"; exit 3; }
for p in "$C/datasets/GISA/answer" "$C/datasets/GISA/trace" "$C/datasets/GISA/gisa.jsonl" "$C/datasets/GISA/GISA-main" "$C/eval_results/gisa_smoke"; do
  test ! -e "$p" || { echo "refusing: gold, traces or a previous run are visible inside the sandbox: $p"; exit 3; }
done
# The gold is also in the clone's packfile, so the PROPERTY is asserted (no git object store reachable
# anywhere under the clone), not only the paths that were masked.
np=$(find "$C" -name "*.pack" -not -path "$AGENT_VENV/*" 2>/dev/null | wc -l)
no=$(find "$C/.git" -type f 2>/dev/null | wc -l)
test "$np" = 0 -a "$no" = 0 || { echo "refusing: $np packfile(s) and $no git object file(s) are readable inside the sandbox -- the gold is recoverable from them"; exit 3; }
grep -q "\"answer\"" "$OUT/inputs/gisa_probe.jsonl" && { echo "refusing: the question file carries gold"; exit 3; }
echo "[sandbox] gold check: working tree masked, 0 packfiles, 0 git objects, question file clean"
# CREDENTIALS: exactly what the chosen backends need, asserted rather than assumed. This sandbox runs
# model-written Python, so a search key the chosen backend cannot spend must not be inside it.
case "$SEARCH_PROVIDER" in
  serper)
    test -n "${SERPER_API_KEY:-}" || { echo "refusing: SF_SEARCH_PROVIDER=serper but SERPER_API_KEY is empty inside the sandbox"; exit 3; }
    test -z "${TAVILY_API_KEY:-}" || { echo "refusing: TAVILY_API_KEY reached a Serper run; do not forward it into the sandbox"; exit 3; }
    unset TAVILY_KEY_INDEX DDGS_PROXY ;;
  tavily)
    test -n "${TAVILY_API_KEY:-}" || { echo "refusing: SF_SEARCH_PROVIDER=tavily but TAVILY_API_KEY is empty inside the sandbox"; exit 3; }
    unset SERPER_API_KEY DDGS_PROXY ;;
  *)
    unset SERPER_API_KEY TAVILY_API_KEY TAVILY_KEY_INDEX DDGS_PROXY ;;
esac
case "$JINA_POLICY" in
  use)  test -n "${JINA_API_KEY:-}" || { echo "refusing: SEARCHOS_JINA_KEY=use but JINA_API_KEY is not inside the sandbox"; exit 3; } ;;
  none) unset JINA_API_KEY SF_JINA_API_KEY ;;
  *) echo "refusing: SEARCHOS_JINA_KEY=$JINA_POLICY (use|none)"; exit 3;;
esac
printf "[sandbox] credentials, by NAME:"
for v in OPENAI_API_KEY SERPER_API_KEY TAVILY_API_KEY JINA_API_KEY; do
  eval "val=\${$v:-}"; printf " %s=%s" "$v" "$([ -n "$val" ] && echo set || echo unset)"
done; echo
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Set explicitly: with SF_SEARCH_PROVIDER unset SearchOS picks a backend from whichever search key it
# finds in the environment.
export SF_SEARCH_PROVIDER=$SEARCH_PROVIDER
export SEARCH_MODEL=$BACKBONE_MODEL
# Page fetching: SearchOS's default backend, the Jina reader. It passes HTTPS_PROXY to its HTTP client
# explicitly, which is why it works behind the egress proxy.
export SF_BROWSER_BACKEND=jina
export SF_BROWSER_DISK_CACHE_DIR="$OUT/page_cache"
export SF_BUILTIN_OPENAI_BASE="$OPENAI_BASE_URL"
export SEARCHOS_BACKBONE=${SEARCHOS_BACKBONE:-$BACKBONE_MODEL} SEARCHOS_SMALL_BACKBONE=${SEARCHOS_SMALL_BACKBONE:-$SMALL_MODEL} SEARCHOS_REASONING_EFFORT=$EFFORT
cd "$C"
SF_PROFILES="$("$AGENT_VENV/bin/python" "$HERE/searchos_sf_profiles.py")" || exit 3
export SF_PROFILES
# The map is re-derived HERE, through the same settings object the run will use, and compared with the
# map recorded before the sandbox existed. It refuses if a role resolves to a model, endpoint, key
# variable or effort other than the recorded one. The per-role listing goes to stderr; the JSON is kept.
"$AGENT_VENV/bin/python" "$HERE/searchos_sf_profiles.py" --verify \
  --expect "$OUT/inputs/role_map.json" > "$OUT/role_map_in_sandbox.json" || exit 3
exec "$AGENT_VENV/bin/python" -m eval.run --benchmark gisa \
  --data-path "$OUT/inputs/gisa_probe.jsonl" \
  --gold-dir "$OUT/inputs/gold_stub" \
  --no-column-hints \
  --ids "$GISA_IDS" \
  --concurrency 1 \
  --output-dir "$OUT/out"
