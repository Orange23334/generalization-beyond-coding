#!/usr/bin/env bash
# DataSTORM on InsightBench: host-side preparation of one run.
#
#     prepare.sh --benchmark insightbench --ids <ids.json> --out <dir>
#
# Runs on the host, before the agent starts and outside any sandbox. It checks the clone and the
# database, stages the tokenizer file, resolves the goals of the requested instances and writes
#   <out>/inputs/instance_card.json   {instance, flag, goal} per id (no gold field)
#   <out>/inputs/adapter/dataset_adapter.py   the gold-free stand-in adapter the runner loads
#   <out>/inputs/env.sh               every setting run.sh needs, resolved (the sandbox forwards
#                                     only the endpoint, the proxy and the search key)
#   <out>/mounts.txt                  one bind mount per line (src:dst[:ro]) for the sidecar
# run.sh calls this script itself when <out>/inputs/env.sh is missing and it can see the host.
#
# Needs: AGENT_DIR (patched clone), AGENT_VENV, psql, and the variables of compare/env.sh.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

SLUG=""; IDS_FILE=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) SLUG=$2; shift 2;;
    --ids)       IDS_FILE=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "prepare.sh: unknown argument $1" >&2; exit 2;;
  esac
done
say() { echo "[$(date +%H:%M:%S)] $*"; }
refuse() { echo "refusing: $1" >&2; exit "${2:-3}"; }
[ "$SLUG" = insightbench ] || refuse "this recipe runs the benchmark insightbench, not '$SLUG'" 2
[ -f "$IDS_FILE" ] || refuse "--ids $IDS_FILE is not a file" 2
[ -n "$OUT" ] || refuse "--out is required" 2
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)

DS=${AGENT_DIR:?AGENT_DIR (the patched DataSTORM clone) is required}
DS=$(cd "$DS" && pwd)
VENV=${AGENT_VENV:-$DS/.venv}
SPECDIR=$COMPARE_REPO/benchmarks/$SLUG
SRC_CACHE=${INSIGHTBENCH_SOURCE_CACHE:-$COMPARE_WORK/datasets/$SLUG}
RELEASED_OUT=${DATASTORM_RELEASED_RESULTS:-$COMPARE_WORK/datasets/insightbench/datastorm_released_results}
# The private PostgreSQL cluster: its socket directory on the host, and its port.
PGSOCKDIR=${DATASTORM_PG_SOCKET_DIR:-$COMPARE_WORK/services/insightbench_pg}
PGPORT_=${DATASTORM_PG_PORT:-5439}
PGSOCK=$PGSOCKDIR/.s.PGSQL.$PGPORT_
PGADMIN=${DATASTORM_PG_ADMIN:-$(id -un)}
MODEL=${DATASTORM_MODEL:-$BACKBONE_MODEL}
REWRITE_MODEL=${DATASTORM_REWRITE_MODEL:-$SMALL_MODEL}

# The usage meter of the run is started after this script, in the same environment. It records the
# request parameters before it removes the keys named in METER_STRIP_KEYS, so with that variable set
# the log could say "medium" for calls that were forwarded without an effort.
[ -z "${METER_STRIP_KEYS:-}" ] || refuse "METER_STRIP_KEYS is set ($METER_STRIP_KEYS); unset it for this run" 2

# ---------------------------------------------------------------- clone / patch / configuration checks
test -d "$DS" || refuse "$DS missing"
test ! -e "$DS/secrets.toml" || refuse "$DS/secrets.toml would replace the metered endpoint (langfuse_llm.py:34 loads it into the environment)"
test "$(grep -c '_pinned_effort = os.environ.get("DATASTORM_REASONING_EFFORT", "medium")' "$DS/knowledge_storm/langfuse_llm.py")" = 2 \
  || refuse "patch 0002 (effort always sent, default medium) is not applied"
grep -q 'os.getenv("DATASTORM_PG_USER", "select_user")' "$DS/knowledge_storm/datatalk_agent/sql_utils.py" \
  || refuse "patch 0001 (database connection from the environment) is not applied"
grep -q 'ast.literal_eval(raw_arg)' "$DS/knowledge_storm/datatalk_agent/agent.py" \
  && grep -q 'name not in set(offered)' "$DS/knowledge_storm/datatalk_agent/agent.py" \
  || refuse "gold-isolation patch 0003 is not applied"
# Unpatched, sandbox_runner.py calls docker.from_env() at IMPORT; inside the sidecar there is no docker
# socket, the lazy import on the first query raises, tree_simulator.py swallows it and the tree finishes
# with no data retrievals at all.
grep -q 'def _get_client' "$DS/knowledge_storm/datatalk_agent/python_modules/sandbox_runner.py" \
  || refuse "patch 0004 (lazy Docker client) is not applied" 11
grep -q 'os.getenv("DATASTORM_MODEL_OVERRIDE") or model_name' "$DS/knowledge_storm/langfuse_llm.py" \
  && grep -q 'kw\["temperature"\] = temperature' "$DS/knowledge_storm/langfuse_llm.py" \
  || refuse "patch 0005 (get_llm omits temperature for gpt-5-family models) is not applied" 11
# The released predictions and scores embed every instance's gold insights, and the orchestrator's
# working directory is the clone.
test ! -e "$DS/results/insight_bench" || refuse "the released results (with the gold insights) are inside the clone. Move them out once:
    mkdir -p $(dirname "$RELEASED_OUT") && mv $DS/results/insight_bench $RELEASED_OUT"
test -z "$(find "$DS" -maxdepth 4 -type l -lname "*$(basename "$RELEASED_OUT")*" 2>/dev/null)" \
  || refuse "the clone links to the moved-out released results"
# tree_simulator.py:31 writes a mirror of the tree into <clone>/display_javascripts, which the
# repository does not contain; a fresh clone cannot complete a run without it.
mkdir -p "$DS/display_javascripts"
test -x "$VENV/bin/python" || refuse "$VENV/bin/python missing"
command -v psql >/dev/null || refuse "psql is not available; the database preconditions cannot be checked"

# ---------------------------------------------------------------- the tokenizer, resolved ON THE HOST
# knowledge_storm/datatalk_agent/library.py:497 calls tiktoken.get_encoding("o200k_base") EVERY time a
# SQL result is rendered into a message. On a cache miss tiktoken downloads the file from
# openaipublic.blob.core.windows.net in the middle of a run, unchecked, and the download fails under a
# network that blocks it. The file is therefore taken from a copy on the host, checked against
# tiktoken's own expected hash, and seeded into the run's TIKTOKEN_CACHE_DIR.
TK_O200K_SHA1=fb374d419588a4632f3f557e76b4b70aebbca790
TK_O200K_SHA256=446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d
TK_CL100K_SHA1=9b5ad71b2ce5302211f9c61530b329a4922fc6a4
TK_CL100K_SHA256=223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7
TK_STAGE=${DATASTORM_TIKTOKEN_STAGE:-$COMPARE_WORK/services/tiktoken_cache}
TK_SOURCES=("$TK_STAGE" "${TIKTOKEN_CACHE_DIR:-/nonexistent}" "${TMPDIR:-/tmp}/data-gym-cache")
tk_find() {  # $1 cache-key file name, $2 expected sha256 -> prints the first source that matches
  local n=$1 want=$2 d
  for d in "${TK_SOURCES[@]}"; do
    test -f "$d/$n" || continue
    test "$(sha256sum "$d/$n" | cut -d' ' -f1)" = "$want" || continue
    echo "$d/$n"; return 0
  done
  return 1
}
TK_O200K_SRC=$(tk_find "$TK_O200K_SHA1" "$TK_O200K_SHA256") || refuse "the o200k_base tiktoken file is not on this host.
  Looked for $TK_O200K_SHA1 with sha256 $TK_O200K_SHA256 in: ${TK_SOURCES[*]}
  Fetch it once, outside the proxied environment:
    TIKTOKEN_CACHE_DIR=$TK_STAGE $VENV/bin/python -c 'import tiktoken; tiktoken.get_encoding(\"o200k_base\")'" 10
TK_CL100K_SRC=$(tk_find "$TK_CL100K_SHA1" "$TK_CL100K_SHA256") || TK_CL100K_SRC=""
say "tiktoken o200k_base resolved on the host: $TK_O200K_SRC"

# ---------------------------------------------------------------- the requested ids
IDS=$(python3 "$HERE/ids_arg.py" "$IDS_FILE") || refuse "could not read ids from $IDS_FILE" 2
test -n "$IDS" || refuse "empty id list"
say "ids: $IDS"

# ---------------------------------------------------------------- per-instance database preconditions
# psql over the SAME unix socket the run will use, so this checks the path that will actually be taken.
# A flag is usable only if BOTH hold: its DataSTORM domain directory exists, AND role ds_flag_N holds
# SELECT on exactly the tables that domain's _lookup_table.csv names (flag_N, plus flag_N_sysuser for the
# nine two-table instances). Every failure is collected and reported once, with the one command that
# loads the missing flags. A role that can read some OTHER set of tables is listed separately, because
# insightbench_pg_load.py grants but never revokes.
PQ="psql -h $PGSOCKDIR -p $PGPORT_ -U $PGADMIN -d insight_bench -tA -v ON_ERROR_STOP=1"
test -S "$PGSOCK" || refuse "$PGSOCK is not a socket (is the PostgreSQL cluster running? See NOTES.md, Services)"
g_su=$($PQ -c "select count(*) from information_schema.role_table_grants where table_schema='public' and grantee='select_user'") \
  || refuse "Postgres on $PGSOCK is not reachable"
test "$g_su" = 0 || refuse "select_user holds $g_su table grants (the per-flag roles are the isolation)"
FLAGS=""; MISSING_FLAGS=""; WRONG_GRANTS=""
for i in ${IDS//,/ }; do
  f=$((i + 1))
  FLAGS="$FLAGS $f"
  dom=$DS/datatalk_domains/insight_bench/insight_bench_$f
  if ! test -f "$dom/db_details.json" || ! test -f "$dom/_lookup_table.csv"; then
    MISSING_FLAGS="$MISSING_FLAGS${MISSING_FLAGS:+,}$f"; continue                 # no domain dir
  fi
  exp=$(python3 -c "import csv,sys;print(','.join(sorted(r['table_name'] for r in csv.DictReader(open(sys.argv[1])))))" "$dom/_lookup_table.csv" 2>/dev/null)
  if [ -z "$exp" ]; then
    MISSING_FLAGS="$MISSING_FLAGS${MISSING_FLAGS:+,}$f"; continue                 # unreadable/empty lookup table: reload
  fi
  g=$($PQ -c "select coalesce(string_agg(table_name, ',' order by table_name),'') from information_schema.role_table_grants where table_schema='public' and grantee='ds_flag_$f' and privilege_type='SELECT'") \
    || refuse "Postgres on $PGSOCK stopped answering while checking ds_flag_$f"
  if [ "$g" = "$exp" ]; then continue; fi
  if [ -z "$g" ]; then
    MISSING_FLAGS="$MISSING_FLAGS${MISSING_FLAGS:+,}$f"                           # no role, or a role with no grant
  else
    WRONG_GRANTS="$WRONG_GRANTS${WRONG_GRANTS:+; }ds_flag_$f may read '$g', expected '$exp'"
  fi
done
if [ -n "$MISSING_FLAGS$WRONG_GRANTS" ]; then
  MSG="the database precondition is not met (checked over $PGSOCK):"
  test -z "$MISSING_FLAGS" || MSG="$MSG
  - flags not loaded (no DataSTORM domain directory, or no SELECT grant for ds_flag_N). Load them on the host
    (no model call; the loader needs pandas, which the agent's environment has):
      AGENT_DIR=$DS DATASTORM_PG_HOST=$PGSOCKDIR DATASTORM_PG_PORT=$PGPORT_ DATASTORM_PG_USER=$PGADMIN \\
        $VENV/bin/python $HERE/insightbench_pg_load.py --only $MISSING_FLAGS"
  test -z "$WRONG_GRANTS" || MSG="$MSG
  - grants that do not match the domain's own table list (the loader GRANTs but never REVOKEs; fix by hand,
    then reload the flag): $WRONG_GRANTS"
  refuse "$MSG" 6
fi
say "database ok over the unix socket (domain dir + exact SELECT grant for every flag); flags:$FLAGS"

# ---------------------------------------------------------------- the run directory
mkdir -p "$OUT/inputs/adapter" "$OUT/clone_rw/display_javascripts" "$OUT/clone_rw/log" "$OUT/tmp" \
         "$OUT/tiktoken_cache" "$OUT/records" "$OUT/home"
: > "$OUT/clone_rw/request_errors.log"
: > "$OUT/clone_rw/debug_logs.log"
: > "$OUT/clone_rw/failed_queries.jsonl"
: > "$OUT/clone_rw/prompts.log"
install -m 644 "$TK_O200K_SRC" "$OUT/tiktoken_cache/$TK_O200K_SHA1" \
  || refuse "could not seed the o200k_base file into $OUT/tiktoken_cache" 10
test "$(sha256sum "$OUT/tiktoken_cache/$TK_O200K_SHA1" | cut -d' ' -f1)" = "$TK_O200K_SHA256" \
  || refuse "the seeded o200k_base file does not match tiktoken's expected hash after the copy" 10
if [ -n "$TK_CL100K_SRC" ]; then install -m 644 "$TK_CL100K_SRC" "$OUT/tiktoken_cache/$TK_CL100K_SHA1" || true; fi

# The instance card: resolved ON THE HOST by the benchmark's own adapter, so the sandbox never sees the
# gold that lives beside it. Only {instance, flag, goal} crosses.
python3 "$HERE/instance_card.py" "$IDS" "$OUT/inputs/instance_card.json" || refuse "could not build the instance card" 9
grep -qiE '"(insights|summary|comparator_published|gt_insight)"' "$OUT/inputs/instance_card.json" \
  && refuse "the instance card contains a gold field" 9
# The stand-in adapter the runner loads. record.json's `adapter_dir` names this copy, which is the
# record of what the agent was handed.
install -m 644 "$HERE/stub_adapter/dataset_adapter.py" "$OUT/inputs/adapter/dataset_adapter.py"
echo "$IDS" > "$OUT/inputs/ids.txt"

# Every setting of the run, resolved, in one file that is inside the run directory.
cat > "$OUT/inputs/env.sh" <<ENVSH
# Generated by sota_agents/datastorm/prepare.sh; sourced by run.sh.
export USER=$(id -un) LOGNAME=$(id -un)
export AGENT_DIR=$DS
export AGENT_VENV=$VENV
export RECIPE_DIR=$HERE
export RUN_IDS=$IDS
export TMPDIR=$OUT/tmp
export TIKTOKEN_CACHE_DIR=$OUT/tiktoken_cache
export TK_O200K_SHA1=$TK_O200K_SHA1
export DATATALK_DOMAINS_ROOT=$DS/datatalk_domains
export INSIGHTBENCH_ADAPTER_DIR=$OUT/inputs/adapter
export INSIGHTBENCH_INSTANCE_CARD=$OUT/inputs/instance_card.json
# The database, over the unix socket. libpq treats a host that starts with '/' as a socket directory
# and composes <host>/.s.PGSQL.<port>. Inside the sidecar the socket is bind-mounted at /pgsock.
export DATASTORM_PG_HOST_SANDBOX=/pgsock
export DATASTORM_PG_HOST_HOST=$PGSOCKDIR
export DATASTORM_PG_PORT=$PGPORT_
# rm.py honours this, which keeps the debug log off the read-only clone.
export DATASTORM_DEBUG_LOG=$OUT/clone_rw/log/debug_rm.log
export DATASTORM_MODEL=$MODEL
export DATASTORM_REASONING_EFFORT=medium
export DATASTORM_REWRITE_MODEL=$REWRITE_MODEL
export DATASTORM_REWRITE_REASONING_EFFORT=medium
export LITELLM_LOCAL_MODEL_COST_MAP=True
ENVSH

# ---------------------------------------------------------------- the mount set, and the gold check
# Every entry is a hole in gold isolation, so every entry carries its reason.
PYHOME=$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")
MOUNTS=(
  "$DS:$DS:ro"                                         # the agent's code, prompts and the instances' datatalk domains; read-only
  "$PYHOME:$PYHOME:ro"                                 # the interpreter the environment links to; without it the environment has no Python
  "$HERE:$HERE:ro"                                     # this recipe folder (run.sh, the runner, the preflight); it holds no benchmark data
  "$PGSOCK:/pgsock/.s.PGSQL.$PGPORT_"                  # the database over its unix socket; no TCP, so no allowlist entry
  "$OUT:$OUT"                                          # the run directory: inputs, records, HOME, TMPDIR, the tokenizer cache
  "$OUT/clone_rw/request_errors.log:$DS/request_errors.log"       # rm.py opens this at IMPORT, relative to cwd (the read-only clone)
  "$OUT/clone_rw/debug_logs.log:$DS/debug_logs.log"               # loguru sink at the repository root, same reason
  "$OUT/clone_rw/failed_queries.jsonl:$DS/failed_queries.jsonl"   # rm.py appends failed queries at the repository root
  "$OUT/clone_rw/display_javascripts:$DS/display_javascripts"     # tree_simulator.py rewrites the tree mirror there after every expansion
  "$OUT/clone_rw/prompts.log:$DS/prompts.log"                     # suql/prompt_continuation.py opens this at IMPORT, relative to cwd
)
case "$VENV/" in "$DS/"*) ;; *) MOUNTS+=("$VENV:$VENV:ro");; esac   # an environment kept outside the clone
GOLD_PATHS=("$SPECDIR" "$SRC_CACHE" "$RELEASED_OUT" "$COMPARE_WORK/datasets/$SLUG" "$COMPARE_WORK/instances/$SLUG" "$COMPARE_WORK/tasks/$SLUG")
# Mechanical gold check: no gold path may be at or under any mount SOURCE, or the other way round.
for m in "${MOUNTS[@]}"; do
  src=${m%%:*}
  for g in "${GOLD_PATHS[@]}"; do
    case "$g/" in "$src/"*) refuse "gold $g is inside mount source $src" 8;; esac
    case "$src/" in "$g/"*) refuse "mount source $src is inside gold $g" 8;; esac
  done
done
printf '%s\n' "${MOUNTS[@]}" > "$OUT/mounts.txt"
say "gold check passed: none of ${#GOLD_PATHS[@]} gold locations is inside any of ${#MOUNTS[@]} mounts"
say "prepared $OUT (mount list in $OUT/mounts.txt)"
