#!/usr/bin/env bash
# RARG on BRIGHT: the agent-specific part of a run.
#
#     run.sh --benchmark bright --ids <ids.json> --out <dir>
#
# Started inside the metered and proxied environment (OPENAI_BASE_URL points at the usage meter,
# OPENAI_API_KEY is set). The run of the paper executes this script inside the egress-control
# sidecar, in an image that exposes the GPU, with the mounts that prepare.sh lists in
# <out>/mounts.txt; there the clone's .git and its query files with gold are masked. Started on the
# host without <out>/inputs/env.sh, the script runs prepare.sh first; on the host the agent's shell
# tool can reach the gold in the clone, which the sandbox prevents.
#
# BRIGHT is four separate corpora and RARG ships one wrapper script per domain, each with its own
# index and model server, so the requested queries are run domain by domain (rarg_run.sh).
# Output: <out>/<domain>/output/results.jsonl (the ranked documents are in `final_text`),
# <out>/<domain>/run_manifest.json and rarg_variant_check.json.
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
[ "$SLUG" = bright ] || { echo "run.sh: this recipe runs the benchmark bright, not '$SLUG'" >&2; exit 2; }
[ -n "$OUT" ] || { echo "run.sh: --out is required" >&2; exit 2; }

if [ ! -f "$OUT/inputs/env.sh" ]; then
  bash "$HERE/prepare.sh" "${ARGS[@]}" || exit $?
fi
# shellcheck source=/dev/null
. "$OUT/inputs/env.sh"
[ -w "${HOME:-/nonexistent}" ] || { mkdir -p "$OUT/home"; export HOME=$OUT/home; }
test -n "${OPENAI_API_KEY:-}" || { echo 'refusing: OPENAI_API_KEY is empty' >&2; exit 3; }

rc_all=0
for DOMAIN in biology earth_science economics robotics; do
  IDS=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]))['domains'].get(sys.argv[2]);print(','.join(d['query_ids']) if d else '')" "$OUT/inputs/ids_by_domain.json" "$DOMAIN")
  [ -n "$IDS" ] || continue
  RARG_PROVENANCE=$OUT/inputs/provenance_$DOMAIN.json \
    bash "$RECIPE_DIR/rarg_run.sh" --domain "$DOMAIN" --run-dir "$OUT/$DOMAIN" --query-ids "$IDS"
  rc=$?
  echo "[run] $DOMAIN: exit $rc"
  [ "$rc" = 0 ] || rc_all=$rc
done
exit $rc_all
