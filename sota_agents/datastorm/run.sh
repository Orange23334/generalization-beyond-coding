#!/usr/bin/env bash
# DataSTORM on InsightBench: the agent-specific part of a run.
#
#     run.sh --benchmark insightbench --ids <ids.json> --out <dir>
#
# Started inside the metered and proxied environment (OPENAI_BASE_URL points at the usage meter;
# OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY and SERPER_API_KEY are set). The run of the
# paper executes this script inside the egress-control sidecar with the mounts that prepare.sh
# lists in <out>/mounts.txt; there only <out>, the clone and this folder are visible, so every
# setting comes from <out>/inputs/env.sh. Started on the host without that file, the script runs
# prepare.sh first.
#
# Output: <out>/records/<id>/record.json (the rewritten insights are the answer), the tree, the
# orchestrator's stdout and stderr and the SQL results of each instance.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SLUG=""; IDS_FILE=""; OUT=""
ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) SLUG=$2; shift 2;;
    --ids)       IDS_FILE=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$SLUG" = insightbench ] || { echo "run.sh: this recipe runs the benchmark insightbench, not '$SLUG'" >&2; exit 2; }
[ -n "$OUT" ] || { echo "run.sh: --out is required" >&2; exit 2; }

if [ ! -f "$OUT/inputs/env.sh" ]; then
  bash "$HERE/prepare.sh" "${ARGS[@]}" || exit $?
fi
# shellcheck source=/dev/null
. "$OUT/inputs/env.sh"
if [ -S "$DATASTORM_PG_HOST_SANDBOX/.s.PGSQL.$DATASTORM_PG_PORT" ]; then
  export DATASTORM_PG_HOST=$DATASTORM_PG_HOST_SANDBOX     # inside the sidecar: the bind-mounted socket
else
  export DATASTORM_PG_HOST=$DATASTORM_PG_HOST_HOST        # on the host: the cluster's own socket directory
fi
[ -w "${HOME:-/nonexistent}" ] || export HOME=$OUT/home

# The tokenizer file was seeded from a hash-checked copy on the host. Check it from here too: if it
# were missing, library.py:497 would try to download it during the run, an unchecked copy fetched in
# the middle of the tree instead of the hash-checked one.
test -s "$TIKTOKEN_CACHE_DIR/$TK_O200K_SHA1" || { echo "refusing: o200k_base is not in TIKTOKEN_CACHE_DIR ($TIKTOKEN_CACHE_DIR); the SQL-result renderer would try to download it" >&2; exit 5; }
# Without the key DataSTORM builds no SerperRM (costorm.py:302-304) and record.json records web_mode
# "none": the benchmark's open-web setting would be lost with nothing failing.
test -n "${SERPER_API_KEY:-}" || { echo "refusing: SERPER_API_KEY is not set; InsightBench runs with web search on Serper" >&2; exit 5; }
test -n "${OPENAI_BASE_URL:-}" || { echo "refusing: OPENAI_BASE_URL is empty (the usage meter is not configured)" >&2; exit 5; }
test -n "${OPENAI_API_KEY:-}" || { echo "refusing: OPENAI_API_KEY is empty" >&2; exit 5; }
if [ "${HARBOR_SANDBOX:-0}" = 1 ]; then
  case "${OPENAI_BASE_URL}" in *127.0.0.1*|*localhost*) echo "refusing: inside the sidecar OPENAI_BASE_URL points at loopback, which is the sidecar's own, not the meter's" >&2; exit 5;; esac
fi
cd "$AGENT_DIR" || exit 6
# Import preflight, with the working directory already set to the clone: every relative-path open the
# import chain does (prompts.log, debug_logs.log, request_errors.log) resolves to a writable file here,
# and the tokenizer file is already staged. A failure here costs nothing; the same failure deep in the
# tree costs the whole tree AND is swallowed by tree_simulator.py, which would leave a finished record
# with no data retrievals in it.
"$AGENT_VENV/bin/python" "$RECIPE_DIR/preflight_imports.py" \
  || { echo "refusing: the DatatalkRM import chain does not import here, so every retrieval would raise and be skipped silently. See the traceback above." >&2; exit 5; }
exec "$AGENT_VENV/bin/python" "$RECIPE_DIR/datastorm_run.py" --output-dir "$OUT/records" --only "$RUN_IDS" --resume --timeout-s 14400
