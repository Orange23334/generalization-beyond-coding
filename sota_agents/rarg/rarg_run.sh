#!/usr/bin/env bash
# RARG on one BRIGHT domain through the authors' own wrapper, behind the usage meter.
#
#   rarg_run.sh --domain <biology|earth_science|economics|robotics> --run-dir DIR \
#               (--query-ids 1,5,9 | --all) [--dry-run]
#
# Called by run.sh once per domain, inside the metered environment (OPENAI_BASE_URL = the usage
# meter, OPENAI_API_KEY). It runs
#     <clone>/scripts/bright/run_ts_mirror_agent_<domain>_no_rerank_nemo_prompt.sh
#     (robotics is named ..._no_rerank_nemo_prompt_rerun2.sh)
# which is RARG, the 51.75 row of the RARG paper (Table 3): PARAGRAPH_RERANK_MODEL=none,
# RG_RERANK_MATCH=0, llama-nv-embed-reasoning-3b only.
#
# WHY NOT RARG+. RARG+ is the paper's best row at 53.36, and its *_emb50_no_rg_rerank_* wrappers are
# present -- but the component that makes it RARG+ was never published. `model_server.py:362-363`
# calls `ensure_qr_import_path()` and then imports `paragraph_splitter` from `qr_head_discovery`, a
# directory that is not in the repository (its top level is data, local-tools,
# outputs_for_demonstration, prompts, scripts, src, third_party, and pyproject declares only ordinary
# PyPI packages). The paper describes the mechanism in one sentence, too little to rebuild. Worse,
# its absence is silent: the call site at :473 sits inside the `try:` at :456 whose
# `except Exception` at :487 logs "[WARN] paragraph rerank (emb) failed, skipping" and continues, so
# the RARG+ wrapper would run to completion and score -- with RARG's behaviour, under RARG+'s name.
# The *_rg_rerank_* wrappers are RARG++ (50.55) and are NOT what this runs either.
#
# What this sets, and nothing else (every other wrapper knob stays at the authors' default, and an
# inherited value for any of them is refused rather than silently changing the configuration):
#   BASE_URL=$OPENAI_BASE_URL (the meter; refused unless its host is 127.0.0.1/localhost, or, under
#     HARBOR_SANDBOX=1, the private address the meter is bound on and that is forwarded as
#     PROXY_SANDBOX_BIND -- inside the sidecar 127.0.0.1 is the container, not the meter)
#   API_KEY=$OPENAI_API_KEY   MODEL=$BACKBONE_MODEL (RARG_MODEL overrides)
#   THINKING_LEVEL: unset -> medium; explicitly empty -> none (reasoning omitted); else as given
#   EMBED_MODEL_PATH = the Hugging Face cache snapshot (the wrapper default <clone>/models/... does not exist)
#   DATASET = DIR/dataset.jsonl, the selected rows of <clone>/data/bright/queries/<domain>.jsonl
#   OUTPUT_ROOT = DIR/output (fresh: the eval's --skip-completed defaults True, so a reused root
#     silently skips); LOG_FILE = DIR/agent.log; CUDA_DEVICE=0
#   MODEL_SERVER_PORT = a free port, KILL_MODEL_SERVER_BEFORE_START=0 (the upstream pre-start kill
#     reads a PID from a shared pidfile; this never kills a PID this run did not start),
#     KILL_MODEL_SERVER_ON_EXIT=1, RUN_IN_FOREGROUND=1 (background mode would return at once)
#   HF offline, HF_HOME from the environment, TMPDIR/XDG_CACHE_HOME under the run directory.
#
# Scope files. With SCOPE_SIZE_PREFIX set (every domain wrapper sets one), model_server.py:332 writes
# them to /tmp/<PREFIX>/<query_id>/scope_N.txt, and tools.py:441-447 recognise scope paths only under
# /tmp (used when SCOPE_PATH_DOT_PREFIX=1, i.e. earth_science). Moving them would change what the
# agent sees and does, so /tmp/<PREFIX> is made a symlink to DIR/scope_tmp for the duration of the
# run and removed after.
#
# Fail-closed checks before any spend: the wrapper is the RARG one (paragraph rerank off); patch
# 0001 (/responses) is applied; rg resolves inside activate.sh's PATH; the index, corpus and
# embedding snapshot exist; GPU 0 has RARG_MIN_FREE_MIB free; /tmp/<PREFIX> and the run dir do not
# exist.
#
# Inside the egress-control sidecar (HARBOR_SANDBOX=1) two of those checks are asked differently, and
# neither is loosened: the meter lives on the docker bridge rather than on loopback, and the patch
# checks cannot use git because <clone>/.git is masked -- it holds the tracked queries files, i.e. the
# answer key. They are made on the host instead (prepare.sh) and this refuses to run without that
# record, which must hash-match the patched files as mounted in the container. After the run the
# check is the mirror image of a RARG+ check: NO embed_recall result may carry <qr_paragraphs>, else
# exit 6 -- if they appear, something turned paragraph rerank back on and the run is not the 51.75 row.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RARG_DIR=${RARG_DIR:-${AGENT_DIR:?AGENT_DIR (the patched RARG clone) is required}}
: "${HF_HOME:?HF_HOME (the Hugging Face cache that holds llama-nv-embed-reasoning-3b) is required}"
EMBED_SNAPSHOT=${RARG_EMBED_MODEL_PATH:-$HF_HOME/hub/models--nvidia--llama-nv-embed-reasoning-3b/snapshots/4234447befe1cac7cf4e995da8fcf64307c60168}
# Measured with RARG's own EmbeddingEngine under a 0.19 memory-fraction cap: 6,128 MiB after load,
# 6,845 MiB peak allocated for an 8,192-token query, 6,173 MiB for paragraph encoding. 14 GB free
# leaves headroom for CUDA context and allocator reserve.
MIN_FREE_MIB=${RARG_MIN_FREE_MIB:-14000}
MODEL_USE=${RARG_MODEL:-${BACKBONE_MODEL:-gpt-5.6-sol}}

domain=""; run_dir=""; qids=""; all=0; dry=0
while [ $# -gt 0 ]; do
  case "$1" in
    --domain) domain=${2:-}; shift 2 ;;
    --run-dir) run_dir=${2:-}; shift 2 ;;
    --query-ids) qids=${2:-}; shift 2 ;;
    --all) all=1; shift ;;
    --dry-run) dry=1; shift ;;
    -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
    *) echo "rarg_run: unknown argument $1" >&2; exit 2 ;;
  esac
done
die() { echo "rarg_run: $*" >&2; exit 2; }
case "$domain" in biology|earth_science|economics|robotics) ;; *) die "--domain must be biology, earth_science, economics or robotics" ;; esac
[ -n "$run_dir" ] || die "--run-dir is required"
case "$run_dir" in /*) ;; *) die "--run-dir must be an absolute path" ;; esac
if [ -n "$qids" ] && [ "$all" = 1 ]; then die "give --query-ids or --all, not both"; fi
if [ -z "$qids" ] && [ "$all" = 0 ]; then die "give --query-ids or --all"; fi

fail=0
bad() { echo "  [preflight FAIL] $*" >&2; fail=1; }
good() { echo "  [preflight ok] $*"; }

# robotics' no-rerank wrapper carries a _rerun2 suffix upstream; the other three do not.
if [ "$domain" = robotics ]; then
  WRAPPER=$RARG_DIR/scripts/bright/run_ts_mirror_agent_robotics_no_rerank_nemo_prompt_rerun2.sh
else
  WRAPPER=$RARG_DIR/scripts/bright/run_ts_mirror_agent_${domain}_no_rerank_nemo_prompt.sh
fi
PY=$RARG_DIR/.venv/bin/python
INDEX_DIR=$RARG_DIR/data/indices/bright_llama_nv_reasoning_3b/$domain
CORPUS_DIR=$RARG_DIR/bright_corpus/$domain
QUERIES=$RARG_DIR/data/bright/queries/$domain.jsonl

# --- configuration is RARG ---------------------------------------------------------------------
if [ -f "$WRAPPER" ]; then
  grep -qx 'PARAGRAPH_RERANK_MODEL="${PARAGRAPH_RERANK_MODEL:-none}"' "$WRAPPER" \
    && grep -qx 'RG_RERANK_MATCH="${RG_RERANK_MATCH:-0}"' "$WRAPPER" \
    && grep -qx 'RUN_IN_FOREGROUND="${RUN_IN_FOREGROUND:-0}"' "$WRAPPER" \
    && ! grep -q 'PARAGRAPH_RERANK_DOC_LIMIT' "$WRAPPER" \
    && good "wrapper $(basename "$WRAPPER") is RARG (paragraph rerank none, no rg rerank)" \
    || bad "wrapper defaults are not the RARG ones: $WRAPPER"
else bad "wrapper missing: $WRAPPER"; fi
# inherited knobs would silently change the authors' configuration
allowed=" BASE_URL API_KEY MODEL THINKING_LEVEL EMBED_MODEL_PATH DATASET OUTPUT_ROOT LOG_FILE CUDA_DEVICE MODEL_SERVER_PORT KILL_MODEL_SERVER_BEFORE_START KILL_MODEL_SERVER_ON_EXIT RUN_IN_FOREGROUND "
if [ -f "$WRAPPER" ]; then
  for k in $(sed -n 's/^\([A-Z_][A-Z0-9_]*\)="\${\1:-.*$/\1/p' "$WRAPPER") TEMPERATURE; do
    case "$allowed" in *" $k "*) continue ;; esac
    if printenv "$k" >/dev/null 2>&1; then bad "inherited environment variable $k is exported; it would override the wrapper's default"; fi
  done
fi
# read by start_model_server.sh / model_server.py / tools.py but not wrapper knobs: never inherit
unset EMBED_BACKEND RG_EMBED_MODEL_PATH RG_EMBED_MODEL_TYPE RG_EMBED_BACKEND RG_EMBED_DEVICE \
      RG_EMBED_MAX_TOKENS RG_EMBED_RERANK_MAX_TOKENS RG_EMBED_RERANK_BATCH_SIZE QR_DEVICE QR_MODEL_PATH \
      QR_HEADS READ_MAX_LINES READ_MAX_BYTES RG_RERANK_SCOPE_QUERY_ONLY SAMPLE_ID RARG_USE_RESPONSES_API

# >>> thinking-level rule (send medium explicitly; fail closed)
if [ -z "${THINKING_LEVEL+x}" ]; then THINKING_LEVEL=medium
elif [ -z "$THINKING_LEVEL" ]; then THINKING_LEVEL=none   # explicitly empty: llm_client omits reasoning
fi
export THINKING_LEVEL
# <<< thinking-level rule

# --- metering ------------------------------------------------------------------------------------
# The endpoint has to be the usage meter, and the meter is not always on loopback. Inside the
# egress-control sidecar the meter is also bound on the docker bridge and the agent is handed
# http://$PROXY_SANDBOX_BIND:<port>/..., because from inside the sandbox 127.0.0.1 is the container
# itself. A loopback-only test therefore refuses its own run.
#
# Exactly ONE more host is accepted, and the point of the check survives: the address the meter is
# bound on, forwarded into the container as PROXY_SANDBOX_BIND, and only when HARBOR_SANDBOX=1 says
# this really is inside that sidecar. That address must be a private (RFC1918) IPv4 LITERAL -- a
# hostname or a routable address here would turn this into "any URL", which is the one thing the
# check exists to prevent -- and the URL must carry a port. With PROXY_SANDBOX_BIND unset this is
# exactly as strict as a loopback-only check.
meter_hosts="127.0.0.1 localhost"
sandbox_bind=${PROXY_SANDBOX_BIND:-}
if [ -n "$sandbox_bind" ] && [ "${HARBOR_SANDBOX:-0}" = 1 ]; then
  case "$sandbox_bind" in
    *[!0-9.]*) bad "PROXY_SANDBOX_BIND='$sandbox_bind' is not an IPv4 literal; refusing to widen the meter check to a name" ;;
    10.*|192.168.*|172.1[6-9].*|172.2[0-9].*|172.3[01].*) meter_hosts="$meter_hosts $sandbox_bind" ;;
    *) bad "PROXY_SANDBOX_BIND='$sandbox_bind' is not a private (RFC1918) address; refusing to widen the meter check to it" ;;
  esac
elif [ -n "$sandbox_bind" ]; then
  echo "  [preflight note] PROXY_SANDBOX_BIND='$sandbox_bind' is set but HARBOR_SANDBOX!=1: the meter must still be on loopback"
fi
meter_host=""
if [[ "${OPENAI_BASE_URL:-}" =~ ^http://([^/:]+):([0-9]{1,5})(/.*)?$ ]]; then meter_host=${BASH_REMATCH[1]}; fi
meter_ok=0
for h in $meter_hosts; do [ -n "$meter_host" ] && [ "$meter_host" = "$h" ] && meter_ok=1; done
if [ "$meter_ok" = 1 ] && [ "$meter_host" = "$sandbox_bind" ]; then
  good "BASE_URL is the sandbox's meter ${OPENAI_BASE_URL} (HARBOR_SANDBOX=1, bound on PROXY_SANDBOX_BIND=$sandbox_bind)"
elif [ "$meter_ok" = 1 ]; then
  good "BASE_URL is the local meter ${OPENAI_BASE_URL}"
else
  bad "OPENAI_BASE_URL='${OPENAI_BASE_URL:-}' is not the usage meter; expected http://<$(echo "$meter_hosts" | tr ' ' '|')>:<port>/... (run this inside the metered environment)"
fi
[ -n "${OPENAI_API_KEY:-}" ] && good "OPENAI_API_KEY present (value not shown)" || bad "OPENAI_API_KEY missing"
[ ! -e "$RARG_DIR/.env" ] && good "no .env in the clone for activate.sh to source over these settings" || bad "the clone has a .env; activate.sh would source it"

# --- provenance: which clone, which patches --------------------------------------------------------
# On the host this is three git questions. Inside the sidecar it cannot be, and not for convenience:
# <clone>/.git IS A COPY OF THE ANSWER KEY. data/bright/queries/<domain>.jsonl is tracked at HEAD,
# so `git show HEAD:data/bright/queries/economics.jsonl` hands the agent gold_ids for the query it is
# answering even with the working tree masked, and the agent's bash tool is
# subprocess.Popen(shell=True) on model-written strings (tools.py:837-841). The sandbox therefore
# mounts an empty directory over .git and carries no git binary -- under which these checks would not
# fail, they would PASS VACUOUSLY (`git diff --name-only` prints "git: command not found" to stderr
# and produces no output). A check that could not run must never report ok.
#
# So under HARBOR_SANDBOX=1 the git questions are answered on the host by prepare.sh before anything
# starts, and this refuses to run without that record. The record is mounted read-only at
# $RARG_PROVENANCE and is not taken on trust: it must name the clone's HEAD, report no tracked change
# beyond the two patched files, and carry sha256s that match the wrapper AND the two patched files AS
# MOUNTED IN THIS CONTAINER -- which is what binds the host's verdict to the code about to run.
# clone_head and clone_diff_sha256 then go into run_manifest.json.
CLONE_HEAD=""; CLONE_DIFF_SHA=""; PROVENANCE_SOURCE=""
if [ "${HARBOR_SANDBOX:-0}" = 1 ]; then
  [ -n "${RARG_PROVENANCE:-}" ] || bad "HARBOR_SANDBOX=1 but RARG_PROVENANCE is unset: cannot locate the host-side provenance record"
  HOST_PROVENANCE=${RARG_PROVENANCE:-/nonexistent}
  if [ -d "$RARG_DIR/.git" ] && [ -z "$(ls -A "$RARG_DIR/.git" 2>/dev/null)" ]; then
    good ".git is the empty mask in here, so the tracked queries files (gold) cannot be recovered from the object store"
  else
    bad "$RARG_DIR/.git is not an empty directory: inside the sandbox it must be masked, it holds gold at HEAD"
  fi
  # 2>&1 goes HERE and not after the heredoc: a redirection alone on the line after the terminator
  # is its own (successful) null command, so `prov=$(... )` would report 0 no matter what python did.
  prov=$(python3 - "$HOST_PROVENANCE" "$WRAPPER" "$RARG_DIR" 2>&1 <<'PY'
import hashlib, json, sys
path, wrapper, rarg = sys.argv[1], sys.argv[2], sys.argv[3]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
d = json.load(open(path))
head = (d.get("clone_head") or "").strip()
if len(head) != 40 or head.strip("0123456789abcdef"):
    raise SystemExit("clone_head is not a commit sha: %r" % head)
files = sorted(d.get("clone_diff_files") or [])
if files != ["activate.sh", "scripts/ts_mirror_agent/llm_client.py"]:
    raise SystemExit("host record reports tracked changes other than the two patched files: %r" % files)
if d.get("wrapper_sha256") != sha(wrapper):
    raise SystemExit("wrapper sha256 in the host record is not the wrapper mounted here")
patched = d.get("patched_file_sha256") or {}
if sorted(patched) != files:
    raise SystemExit("host record carries no sha256 for the patched files (needs patched_file_sha256 for %s)" % files)
for rel, want in sorted(patched.items()):
    got = sha("%s/%s" % (rarg, rel))
    if got != want:
        raise SystemExit("%s as mounted here is not the file the host verified against the patch files" % rel)
print("%s %s" % (head, (d.get("clone_diff_sha256") or "").strip()))
PY
)
  prov_rc=$?
  if [ "$prov_rc" = 0 ]; then
    CLONE_HEAD=${prov%% *}; CLONE_DIFF_SHA=${prov##* }
    PROVENANCE_SOURCE="$HOST_PROVENANCE (host-side: .git is masked in the sandbox because it holds gold)"
    good "host-side provenance accepted: clone ${CLONE_HEAD:0:12}, only llm_client.py + activate.sh modified, and both patched files plus the wrapper hash-match what is mounted here"
  else
    bad "host-side provenance record unusable ($HOST_PROVENANCE): $(echo "$prov" | tr '\n' ' ' | tail -c 300)"
  fi
else
  # The patch files carry a note before the diff, and the abbreviated blob ids of the `index` line
  # depend on the repository, so the comparison is on the diff body without that line.
  patch_body() { sed -n '/^diff --git /,$p' "$1" | grep -v '^index '; }
  if git -C "$RARG_DIR" diff scripts/ts_mirror_agent/llm_client.py | grep -v '^index ' | cmp -s - <(patch_body "$HERE/patches/0001-responses-api-adapter.patch"); then
    good "patch 0001 (/responses adapter) is exactly the clone's llm_client.py diff"
  else bad "llm_client.py differs from patches/0001"; fi
  if git -C "$RARG_DIR" diff activate.sh | grep -v '^index ' | cmp -s - <(patch_body "$HERE/patches/0002-activate-local-ripgrep.patch"); then
    good "patch 0002 (activate.sh local ripgrep PATH line) is exactly the clone's activate.sh diff"
  else bad "activate.sh differs from patches/0002"; fi
  other_diff=$(git -C "$RARG_DIR" diff --name-only | grep -v -x -e scripts/ts_mirror_agent/llm_client.py -e activate.sh || true)
  [ -z "$other_diff" ] && good "no other tracked source changes" || bad "unexpected tracked changes: $other_diff"
  CLONE_HEAD=$(git -C "$RARG_DIR" rev-parse HEAD 2>/dev/null)
  CLONE_DIFF_SHA=$(git -C "$RARG_DIR" diff 2>/dev/null | sha256sum | cut -d' ' -f1)
  PROVENANCE_SOURCE="git in this process"
fi

# --- the RARG+ entry-point code is absent, and this run does not want it --------------------------
# RARG's wrapper sets PARAGRAPH_RERANK_MODEL=none and never reaches the `paragraph_splitter` import
# (see the note at the top of this file). Kept as a positive assertion: the directory really is
# absent, so nobody can later believe this run was RARG+.
if [ -d "$RARG_DIR/qr_head_discovery" ]; then
  bad "$RARG_DIR/qr_head_discovery now exists: RARG+ may be reproducible after all, and the choice of the RARG row should be revisited before this runs"
else
  good "qr_head_discovery absent, as expected: this is the RARG row, not RARG+"
fi

# --- tools, data, model, GPU -----------------------------------------------------------------------
rgv=$(bash -c "source '$RARG_DIR/activate.sh' >/dev/null 2>&1; command -v rg && rg --version | head -1" 2>/dev/null)
case "$rgv" in "$RARG_DIR"/local-tools/*"ripgrep 14.1.1"*) good "rg in the tool PATH: $(echo "$rgv" | tr '\n' ' ')" ;; *) bad "rg does not resolve to local-tools ripgrep 14.1.1 under activate.sh: $rgv" ;; esac
[ -f "$INDEX_DIR/index.faiss" ] && [ -f "$INDEX_DIR/paths.json" ] && good "index $INDEX_DIR" || bad "index missing: $INDEX_DIR"
[ -d "$CORPUS_DIR" ] && good "corpus $CORPUS_DIR" || bad "corpus missing: $CORPUS_DIR"
[ -f "$EMBED_SNAPSHOT/config.json" ] && [ -f "$EMBED_SNAPSHOT/llama_bidirectional_model.py" ] && good "embedding snapshot $EMBED_SNAPSHOT" || bad "embedding snapshot missing: $EMBED_SNAPSHOT"
[ -x "$PY" ] || bad "venv python missing: $PY"
free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
if [ -n "$free_mib" ] && [ "$free_mib" -ge "$MIN_FREE_MIB" ]; then good "GPU 0 free ${free_mib} MiB >= ${MIN_FREE_MIB}"; else bad "GPU 0 free '${free_mib}' MiB < ${MIN_FREE_MIB}"; fi
prefix=$(sed -n 's/^SCOPE_SIZE_PREFIX="\${SCOPE_SIZE_PREFIX:-\([A-Za-z0-9_]*\)}"$/\1/p' "$WRAPPER" 2>/dev/null)
if [ -z "$prefix" ]; then bad "no SCOPE_SIZE_PREFIX default in the wrapper"
elif [ -e "/tmp/$prefix" ] || [ -L "/tmp/$prefix" ]; then bad "/tmp/$prefix exists (stale scope files would be renumbered into this run)"
else good "/tmp/$prefix free for this run's scope symlink"; fi
[ ! -e "$run_dir" ] && good "run dir is fresh" || bad "run dir exists: $run_dir"

sel=$(python3 - "$QUERIES" "$qids" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
want = [q.strip() for q in sys.argv[2].split(",") if q.strip()]
ids = [str(r["id"]) for r in rows]
if not want:
    print(",".join(ids)); sys.exit(0)
missing = [w for w in want if w not in ids]
dup = len(set(want)) != len(want)
if missing or dup:
    print("ERR missing=%s dup=%s" % (missing, dup)); sys.exit(1)
print(",".join(want))
PY
) && good "queries selected: ${sel:0:120} ($(echo "$sel" | tr ',' '\n' | grep -c .) rows)" || bad "query selection failed: $sel"

echo "  plan: domain=$domain model=$MODEL_USE thinking_level=$THINKING_LEVEL scope_prefix=$prefix run_dir=$run_dir"
if [ "$dry" = 1 ]; then echo "  dry run: nothing launched (preflight failures: $fail)"; exit $fail; fi
[ "$fail" = 0 ] || { echo "rarg_run: preflight failed; nothing launched" >&2; exit 2; }

# --- launch ----------------------------------------------------------------------------------------
mkdir -p "$run_dir/tmp" "$run_dir/scope_tmp" "$run_dir/cache" "$RARG_DIR/logs"
python3 - "$QUERIES" "$sel" "$run_dir/dataset.jsonl" <<'PY'
import json, sys
# Gold is stripped here because this file is the only path by which the benchmark's rows reach the
# run, and everything downstream inherits it: the upstream runner writes the row it is given into
# query_dir/item.json, which is also the agent's own output directory
# (run_ts_mirror_agent_bright_eval.py:232-234, :182), while the agent's bash tool runs unsandboxed
# with the corpus as its cwd and the queries file two directories above it. Keeping gold out
# of the input keeps it out of the agent's reach. Scoring is unaffected: score.py takes gold from
# the benchmark's dataset_adapter (`ir["gold_ids"]`), not from the run's rows. Note that the
# upstream runner writes the key back as `row.get("gold_ids", [])`, an empty list, and that
# rarg_reported_ndcg is 0.0 on every row of a stripped run, because RARG scored itself against the
# gold it was not given.
DROP = ("gold_ids", "gold_ids_long", "gold_answer", "excluded_ids", "reasoning")
want = sys.argv[2].split(",")
rows = {str(json.loads(l)["id"]): json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()}
dropped = set()
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for w in want:
        row = dict(rows[w])
        for k in DROP:
            if row.pop(k, None) is not None: dropped.add(k)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print("  dataset.jsonl: stripped gold fields -> %s" % (", ".join(sorted(dropped)) or "none present"))
PY
PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
PIDFILE=$RARG_DIR/logs/model_server_$PORT.pid
SLOG=$RARG_DIR/logs/model_server_$PORT.log
[ ! -e "$PIDFILE" ] && [ ! -e "$SLOG" ] || die "pid/log file for port $PORT already exists"
ln -s "$run_dir/scope_tmp" "/tmp/$prefix" || die "could not create /tmp/$prefix symlink"

cleanup() {
  if [ -f "$PIDFILE" ]; then
    spid=$(cat "$PIDFILE" 2>/dev/null || true)
    # the pidfile did not exist before this run, so its PID is the server this run started;
    # still confirm the command line before signalling, in case the PID was recycled
    if [ -n "$spid" ] && tr '\0' ' ' < "/proc/$spid/cmdline" 2>/dev/null | grep -qF -- "model_server_bright.py --port $PORT "; then
      kill -TERM "$spid" 2>/dev/null || true
      for _ in $(seq 1 30); do kill -0 "$spid" 2>/dev/null || break; sleep 1; done
      kill -0 "$spid" 2>/dev/null && kill -KILL "$spid" 2>/dev/null
      echo "rarg_run: stopped model server PID $spid"
    fi
    rm -f "$PIDFILE"
  fi
  # start_model_server.sh reassigns the wrapper's LOG_FILE when sourced, so in foreground mode the
  # agent's tee and the model server write the same file; keep it, named for what it is
  [ -f "$SLOG" ] && mv "$SLOG" "$run_dir/model_server_and_agent_tee.log"
  if [ -L "/tmp/$prefix" ] && [ "$(readlink "/tmp/$prefix")" = "$run_dir/scope_tmp" ]; then rm -f "/tmp/$prefix"; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

# clone_head / clone_diff_sha256 were settled in the provenance section above -- by git on the host,
# or, inside the sandbox where .git is masked because it holds gold, from the host record that names
# this clone and hash-matches the patched files as mounted.
python3 - "$run_dir/run_manifest.json" <<PY
import hashlib, json, sys
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
m = {"domain": "$domain", "wrapper": "$WRAPPER", "wrapper_sha256": sha("$WRAPPER"),
     "clone_head": "$CLONE_HEAD",
     "clone_diff_sha256": "$CLONE_DIFF_SHA",
     "provenance_source": "$PROVENANCE_SOURCE",
     "harbor_sandbox": "${HARBOR_SANDBOX:-0}",
     "model": "$MODEL_USE", "thinking_level": "$THINKING_LEVEL", "base_url": "${OPENAI_BASE_URL}",
     "embed_model_path": "$EMBED_SNAPSHOT", "index_dir": "$INDEX_DIR", "index_meta": json.load(open("$INDEX_DIR/meta.json")),
     "corpus_dir": "$CORPUS_DIR", "queries": "$sel".split(","), "model_server_port": $PORT,
     "scope_symlink": "/tmp/$prefix -> $run_dir/scope_tmp", "rg": """$rgv""", "gpu0_free_mib_at_start": int("$free_mib")}
json.dump(m, open(sys.argv[1], "w"), indent=1)
PY

export BASE_URL="$OPENAI_BASE_URL" API_KEY="$OPENAI_API_KEY" MODEL="$MODEL_USE"
export EMBED_MODEL_PATH="$EMBED_SNAPSHOT" DATASET="$run_dir/dataset.jsonl" OUTPUT_ROOT="$run_dir/output"
export LOG_FILE="$run_dir/agent.log" CUDA_DEVICE=0 MODEL_SERVER_PORT="$PORT"
export KILL_MODEL_SERVER_BEFORE_START=0 KILL_MODEL_SERVER_ON_EXIT=1 RUN_IN_FOREGROUND=1 RARG_USE_RESPONSES_API=1
export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$run_dir/tmp" XDG_CACHE_HOME="$run_dir/cache" TRITON_CACHE_DIR="$run_dir/cache/triton"
t0=$(date +%s)
echo "rarg_run: launching $(basename "$WRAPPER") on $(echo "$sel" | tr ',' '\n' | grep -c .) queries, port $PORT"
bash "$WRAPPER" > "$run_dir/wrapper.out" 2>&1
rc=$?
echo "rarg_run: wrapper exit $rc after $(( $(date +%s) - t0 )) s"

# --- RARG really ran: NO embed_recall result carries entry-point paragraphs -------------------------
# Paragraph rerank is off in this wrapper, so
# <qr_paragraphs> must never appear; if it does, something turned it back on and the run is not the
# 51.75 row it claims to be.
python3 - "$run_dir" <<'PY'
import json, re, sys, glob, os
run = sys.argv[1]; out = {"queries": {}, "wrong_variant": False}
for ev in sorted(glob.glob(os.path.join(run, "output", "*", "events.jsonl"))):
    qid = os.path.basename(os.path.dirname(ev)); n = k = 0
    for line in open(ev, encoding="utf-8"):
        try: e = json.loads(line)
        except Exception: continue
        if e.get("type") == "tool_execution_end" and e.get("toolName") == "embed_recall":
            text = "".join(b.get("text", "") for b in (e.get("result") or {}).get("content") or [] if isinstance(b, dict))
            n += 1; k += bool(re.search(r"<qr_paragraphs>[\s\S]*?</qr_paragraphs>", text))
    out["queries"][qid] = {"embed_recall": n, "with_qr_paragraphs": k}
    if k: out["wrong_variant"] = True
json.dump(out, open(os.path.join(run, "rarg_variant_check.json"), "w"), indent=1)
print("rarg_run: variant check (RARG expects zero qr_paragraphs)", json.dumps(out)[:400])
sys.exit(6 if out["wrong_variant"] else 0)
PY
chk=$?
[ "$rc" != 0 ] && exit "$rc"
exit "$chk"
