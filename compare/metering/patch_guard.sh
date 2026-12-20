#!/usr/bin/env bash
# patch_guard.sh -- SOURCED, never executed, by the run script of a purpose-built agent:
#
#     . "$COMPARE_REPO/compare/metering/patch_guard.sh"
#
# WHY THIS FILE EXISTS. Three things can make a finished run mean something other than it claims:
#
#  (1) THE CLONE IS NOT THE PINNED COMMIT PLUS THE RECIPE'S PATCHES. A patch that was never applied,
#      applied twice, or edited by hand changes the agent. A per-patch `git apply --reverse --check`
#      cannot settle this once a later patch touches the same lines as an earlier one, so
#      patch_reconstruct rebuilds the patched files from the pinned commit and compares bytes.
#  (2) A BIND-MOUNTED CLONE CAN BE EDITED WHILE THE RUN IS ALIVE. A run that starts one fresh
#      container per question and mounts the clone into each one silently changes agent between two
#      questions when the clone is edited in between. guard_snapshot / guard_watch / guard_verify
#      record the identity of every mounted tree at the start, re-check it while the run is alive
#      and again at the end, and make a change impossible to miss.
#  (3) `cost / k` CHARGES ITEMS THE RUN DID NOT PAY FOR. A run that resumes skips every id whose
#      record already exists, and its bill covers only the rest. paid_snapshot / paid_report count
#      what the run actually executed, by comparing each expected record file before and after, so
#      that cost per item is divided by the right number (usage_meter.py --paid-items).
#
# NOTHING HERE SPENDS, KILLS A RUN, OR PULLS. Every function is read-only against the clones and
# writes only under the caller's own run directory (and a temporary directory).
#
# ------------------------------------------------------------------------------------------------
# INTERFACE
#
#   patch_reconstruct <clone> <expected HEAD|-> <patch dir> "<patch names in order|ALL>" [<file> ...]
#       Take the listed files as they are at the clone's HEAD, apply the patches in the given order,
#       and require the result to be byte-identical to the clone's working tree. With no file list,
#       the files are the ones the patches touch. Exit 0 = reconstructed; 1 = the working tree is
#       not HEAD + these patches (the differing files are printed); 2 = usage, a missing patch, or
#       HEAD is not the expected commit.
#
#   guard_snapshot <state.json> <label>=<path> [<label>=<path> ...]
#       Record the identity of each mounted tree. GUARD_PRUNE (space-separated absolute paths) names
#       subtrees to leave out: use it for anything the run itself writes INSIDE a clone (an index or
#       an experiments folder mounted read-write, for instance), or the guard would report the run's
#       own output as tampering.
#
#   guard_verify <state.json> [<tag>]
#       Re-check. Exit 0 = every tree is as it was; exit 1 = at least one changed, in which case the
#       change is printed loudly, appended to state.json's "changes" list, and "dirty" is set true;
#       exit 3 = inconclusive (a walk error or two probes that disagree).
#
#   guard_watch <state.json> <pid> [<interval_s>]
#       Background poll of guard_verify while <pid> lives, so a mid-run edit is caught WITH A
#       TIMESTAMP rather than only noticed at the end. Echoes the watcher pid; the caller records it
#       and kills it by that pid (never by pattern).
#
#   guard_is_dirty <state.json>        -> 0 if the run was marked dirty at any point
#   guard_json     <state.json>        -> print the guard record
#
#   paid_snapshot <paid.json> <ids_csv> <record_path_template>
#       <record_path_template> contains the literal {id}; e.g. "$RUN/out/{id}.json" or
#       "$R/out/{id}/record.json". {id:06d} zero-pads (query_000050.json), and a template with a
#       glob (.../run_{id}/*/results_*.json) matches by glob. Called BEFORE the run.
#   paid_report   <paid.json> [<extra_json>]
#       Called AFTER. Rewrites paid.json with k_requested / k_preexisting / k_paid / ids_paid /
#       ids_skipped_resumed, and prints it. k_paid is the honest denominator for cost per item.
#
#   THE WRAPPERS A RUN SCRIPT CALLS (in this order):
#     guard_begin <run_stem> <label>=<path>...   snapshot -> <run_stem>.clone_guard.json (exit 5 if it fails)
#     guard_start <pid>                          poll while <pid> lives; watcher pid recorded in GUARD_WATCH_PID
#     guard_check [<tag>]                        an extra check now (between items) -> GUARD_LAST_RC
#     guard_end                                  stop the watcher, final check -> GUARD_RC (1 = dirty at ANY point)
#     paid_begin <run_stem> <ids_csv> <template> baseline of the record files -> <run_stem>.paid_items.json
#     paid_end                                   count what this run executed -> K_PAID
#     paid_declare <run_stem> <k> <ids_csv> <why this run cannot resume> [<executed>]
#                                                for a run with no per-id record to compare
#     guard_annotate <metrics.json> [<extra_json>]  merge clone_guard + paid_items (+ cost per PAID item)
#                                                into the run's own record; the file is created if absent
#     guard_exit <rc> [<score_rc>] [<effort_rc>] exit 12 if dirty; 13 if the agent exited 0 but
#                                                scoring died; 14 if the effort audit failed; else <rc>
#     meter_cost_usd <usage.jsonl>               cost_usd from the meter's --summary, or "null"
#     score_interpreter <slug> [candidate ...]   the first interpreter that imports the benchmark's evaluator
#   A path under GUARD_PRUNE (set before guard_begin) is left out of the digests AND recorded in the
#   state file, so the watcher and the final check prune exactly what the snapshot pruned.
#
# TWO WAYS TO NAME A TREE.
#     <label>=<path>                       DIRECTORY MODE. Every file under <path> is digested. This
#                                          is right for an AGENT CLONE: the run executes the clone as
#                                          a whole and any change to it changes the agent.
#     <label>=<path>|<rel>,<rel>,...       FILE-LIST MODE. Only the named paths, relative to <path>,
#                                          are digested. Nothing else under <path> is even looked at.
#
#   FILE-LIST MODE EXISTS BECAUSE DIRECTORY MODE OVER-FIRES ON A SHARED FOLDER. A folder that holds
#   the scripts of several agents side by side is not one run's tree: registered as a whole, an edit
#   to a file that this run never loads marks it dirty and stops it. Name the files the run executes.
#
#   THE DIRECTORY IS STILL THE TREE. In file-list mode the record keeps `path` = the directory, so a
#   reader that asks whether the baseline covers a directory (by realpath of trees[].path) still
#   finds it. The record gains `mode` and `files` so the scope is visible.
#
#   WHAT FILE-LIST MODE DIGESTS, per named entry, ABSENCE INCLUDED:
#     present  -> meta "<rel> <size> <mtime_ns>", src "<rel> <sha256 of the bytes>"
#     absent   -> "<rel> ABSENT" in both, so a named file that DISAPPEARS or APPEARS mid-run is a
#                 change, not a silently shorter listing
#     I/O error-> "<rel> ERROR" and the error counter goes up. THIS DOES NOT MAKE IT INCONCLUSIVE:
#                 the ERROR token is part of the digest, so src_sha also changes, and guard_verify
#                 ends `1 if diffs else (3 if inconclusive else 0)` -- DIFFS WIN. An unreadable
#                 named file therefore reads DIRTY (in directory mode as well, where sha256sum drops
#                 the line and the digest moves), so do not rely on a transient I/O error being
#                 survivable.
#   The file COUNT is len(the list) and is therefore CONSTANT across probes. That is deliberate: the
#   "the listing lost files -> inconclusive" rule below is a defence against a truncated find(1) walk,
#   and in file-list mode there is no walk to truncate, so a vanished named file must reach the DIRTY
#   path and not be excused as a short listing.
#   The extension filter (*.py/*.sh/...) that src_sha applies in directory mode is NOT applied here:
#   the list is explicit, so a named .yaml data file or a named extensionless file is read.
#   A relative entry must not contain whitespace or a comma -- guard_verify rebuilds the spec from the
#   state file and re-splits it on whitespace; guard_snapshot refuses a list that would not survive it.
#
# THE DIGEST, STATED PLAINLY SO NOBODY OVERREADS IT.
#   meta_sha  sha256 over "<relpath> <size> <mtime_ns>" for every file in the tree, .git excluded.
#   src_sha   sha256 over the CONTENTS of every *.py *.sh *.yaml *.yml *.json *.toml *.cfg *.txt
#             under 2 MB, with .git, virtualenvs, node_modules, caches and site-packages pruned.
#   git_head  `git rev-parse HEAD`, a pure read (no `git status`: that refreshes .git/index and
#             would make the guard trip on itself).
#   The clones carry their patches as UNCOMMITTED worktree edits (so that HEAD still shows the
#   pinned commit), so git_head alone proves nothing and src_sha is the load-bearing field. An edit
#   that preserved both size and nanosecond mtime would slip past meta_sha; src_sha reads the bytes,
#   so for source files nothing slips past.
# ------------------------------------------------------------------------------------------------

PATCH_GUARD_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$PATCH_GUARD_DIR/../env.sh"

patch_reconstruct() {   # <clone> <expected HEAD|-> <patch dir> "<names in order|ALL>" [<file> ...] -> 0 ok, 1 differs, 2 usage
  local clone=$1 want=$2 pdir=$3 names=$4; shift 4 || { echo "[patch] usage: patch_reconstruct <clone> <head|-> <patch dir> \"<names|ALL>\" [file ...]" >&2; return 2; }
  local files=("$@") patches=() n p f head tmp rc=0 bad=""
  head=$(git -C "$clone" rev-parse HEAD 2>/dev/null) || { echo "[patch] $clone is not a git clone" >&2; return 2; }
  if [ "$want" != "-" ] && [ "$head" != "$want" ]; then
    echo "[patch] $clone is at $head, not at the pinned commit $want" >&2; return 2
  fi
  if [ "$names" = "ALL" ]; then
    while IFS= read -r p; do patches+=("$p"); done < <(ls "$pdir"/*.patch 2>/dev/null | LC_ALL=C sort)
  else
    for n in $names; do patches+=("$pdir/${n%.patch}.patch"); done
  fi
  [ ${#patches[@]} -gt 0 ] || { echo "[patch] no patch named in $pdir" >&2; return 2; }
  for p in "${patches[@]}"; do [ -f "$p" ] || { echo "[patch] $p is missing" >&2; return 2; }; done
  if [ ${#files[@]} -eq 0 ]; then
    # the files the series touches, from the patches themselves
    while IFS= read -r f; do [ -n "$f" ] && files+=("$f"); done < <(
      for p in "${patches[@]}"; do git apply --numstat "$p" 2>/dev/null | cut -f3; done | LC_ALL=C sort -u)
  fi
  [ ${#files[@]} -gt 0 ] || { echo "[patch] the patches name no file" >&2; return 2; }
  tmp=$(mktemp -d) || return 2
  # HEAD's copies of the files; a file that a patch creates is not at HEAD and starts absent
  for f in "${files[@]}"; do
    if git -C "$clone" cat-file -e "HEAD:$f" 2>/dev/null; then
      git -C "$clone" archive HEAD -- "$f" 2>/dev/null | tar -x -C "$tmp" 2>/dev/null \
        || { rm -rf "$tmp"; echo "[patch] could not take HEAD's copy of $f out of $clone" >&2; return 2; }
    fi
  done
  # GIT_CEILING_DIRECTORIES: `git apply` must treat the temporary directory as a plain tree even
  # when the temporary directory happens to sit inside some repository
  for p in "${patches[@]}"; do
    ( cd "$tmp" && GIT_CEILING_DIRECTORIES="$(dirname "$tmp")" git apply "$p" ) 2>/dev/null \
      || { rm -rf "$tmp"; echo "[patch] $(basename "$p") does not apply on top of HEAD and the patches before it"; return 1; }
  done
  for f in "${files[@]}"; do
    if [ ! -e "$tmp/$f" ] && [ ! -e "$clone/$f" ]; then continue; fi      # deleted by the series, absent in the clone
    cmp -s "$tmp/$f" "$clone/$f" || { rc=1; bad="$bad $f"; }
  done
  rm -rf "$tmp"
  if [ $rc = 0 ]; then
    echo "[patch] $clone = ${head:0:12} + ${#patches[@]} patch(es), byte-identical in ${#files[@]} file(s)"
  else
    echo "[patch] the patches do not reconstruct $clone's working tree; differing file(s):$bad"
  fi
  return $rc
}

_guard_prune_expr() {   # builds the find(1) prune expression from GUARD_PRUNE + the fixed list
  local p
  printf '%s' "-name .git -prune -o -name __pycache__ -prune -o -name .mypy_cache -prune -o"
  printf '%s' " -name .pytest_cache -prune -o -name .ruff_cache -prune -o"
  for p in ${GUARD_PRUNE:-}; do printf ' -path %q -prune -o' "$p"; done
}

# THE DIGESTS RETURN "<sha>:<file_count>:<errors>", AND THAT IS NOT DECORATION.
# A cold-cache walk of several large clones on a loaded machine can come back with a DIFFERENT
# digest than two warm walks a minute later while not one file has changed. A walk that loses a
# directory to a transient error and hides it behind 2>/dev/null produces a short listing and a
# different sha: a FALSE "the agent changed", which is worse than no guard at all because it teaches
# everyone to ignore the alarm. So the count and the error text travel with the sha, a shrinking
# count or a new error is reported as INCONCLUSIVE rather than DIRTY, and guard_verify re-probes
# before it shouts.
# -mindepth 1: the prune tests must not apply to the STARTING POINT, or a tree whose root is itself
# named like a virtual environment (.venv-<name>, _conda) would prune itself and digest nothing. A
# tree that is a single FILE (a runner script, a CSV) has depth 0 and is digested as itself.
_guard_depth() { [ -d "$1" ] && printf -- '-mindepth 1' || printf ''; }
_guard_meta_sha() {     # <path> -> "<sha>:<count>:<errors>" over "<relpath> <size> <mtime_ns>"
  local t=$1 err out n sha
  err=$(mktemp); out=$(mktemp)
  eval "find \"\$t\" $(_guard_depth "$t") $(_guard_prune_expr) -type f -printf '%P %s %T@\n'" 2>"$err" \
    | LC_ALL=C sort > "$out"
  n=$(wc -l < "$out"); sha=$(sha256sum < "$out" | cut -d' ' -f1)
  printf '%s:%s:%s\n' "$sha" "$n" "$(wc -l < "$err")"
  rm -f "$err" "$out"
}

_guard_src_sha() {      # <path> -> "<sha>:<count>:<errors>" over the CONTENTS of the source files
  local t=$1 err out n sha
  err=$(mktemp); out=$(mktemp)
  eval "find \"\$t\" $(_guard_depth "$t") $(_guard_prune_expr) \
        -name node_modules -prune -o -name site-packages -prune -o \
        -name '.venv*' -prune -o -name 'venv' -prune -o -name '_conda' -prune -o \
        -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.yml' \
                   -o -name '*.json' -o -name '*.toml' -o -name '*.cfg' -o -name '*.txt' \) \
        -size -2M -print0" 2>"$err" \
    | LC_ALL=C sort -z | xargs -0 -r sha256sum 2>>"$err" > "$out"
  n=$(wc -l < "$out"); sha=$(sha256sum < "$out" | cut -d' ' -f1)
  printf '%s:%s:%s\n' "$sha" "$n" "$(wc -l < "$err")"
  rm -f "$err" "$out"
}

_guard_list_sha() {     # <resolved base> <rel1,rel2,...> -> "<meta_sha>:<n>:<err><TAB><src_sha>:<n>:<err>"
  # python3, not find(1): this walks nothing, it stats and reads exactly the named paths. os.stat +
  # st_mtime_ns (an int, not find's %T@ float) so a restored mtime is byte-identical and the ONLY
  # thing that can then differ is src_sha -- which reads the bytes, so a content edit that restored
  # the mtime is still caught.
  GUARD_LIST_BASE="$1" GUARD_LIST_FILES="$2" python3 - <<'PY'
import hashlib, os, sys
base = os.environ["GUARD_LIST_BASE"]
rels = sorted({r for r in os.environ["GUARD_LIST_FILES"].split(",") if r})
meta, src, errors = [], [], 0
for rel in rels:
    p = os.path.join(base, rel)
    try:
        st = os.stat(p)
    except FileNotFoundError:
        meta.append("%s ABSENT" % rel); src.append("%s ABSENT" % rel); continue
    except OSError as e:
        meta.append("%s ERROR" % rel); src.append("%s ERROR" % rel); errors += 1; continue
    meta.append("%s %d %d" % (rel, st.st_size, st.st_mtime_ns))
    try:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        src.append("%s %s" % (rel, h.hexdigest()))
    except OSError:
        src.append("%s ERROR" % rel); errors += 1
def dig(lines):
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()
# n is len(the list), CONSTANT across probes -- see the header: a vanished named file must read DIRTY
sys.stdout.write("%s:%d:%d\t%s:%d:%d\n" % (dig(meta), len(rels), errors, dig(src), len(rels), errors))
PY
}

_guard_probe() {        # <label> <path> [<rel,rel,...>] -> "label<TAB>path<TAB>meta<TAB>src<TAB>head<TAB>files"
  local label=$1 path=$2 files=${3:-} head=- pair
  # RESOLVE THE PATH FIRST. find(1) does not descend a symlink it is given as a starting point, so a
  # clone reached through a symlink digests NOTHING (sha256 of the empty string) and would read
  # "clean" forever. A vacuous pass is the one thing a guard must never produce; guard_snapshot
  # below also refuses a tree that digests 0 files.
  path=$(readlink -f "$path" 2>/dev/null || printf '%s' "$path")
  if [ -d "$path/.git" ] || [ -f "$path/.git" ]; then
    head=$(git -C "$path" rev-parse HEAD 2>/dev/null || echo '-')
  fi
  if [ -n "$files" ]; then
    pair=$(_guard_list_sha "$path" "$files")
    printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$path" "$pair" "$head" "$files"
    return 0
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$path" "$(_guard_meta_sha "$path")" \
         "$(_guard_src_sha "$path")" "$head" "-"
}

_guard_probe_all() {    # <label>=<path>[|<rel>,<rel>...]... -> the probe lines for all of them
  local spec label rest path files
  for spec in "$@"; do
    label=${spec%%=*}; rest=${spec#*=}
    case $rest in
      *'|'*) path=${rest%%|*}; files=${rest#*|} ;;
      *)     path=$rest;       files=          ;;
    esac
    [ -e "$path" ] || { printf '%s\t%s\tMISSING:0:0\tMISSING:0:0\t-\t%s\n' \
                               "$label" "$path" "${files:--}"; continue; }
    _guard_probe "$label" "$path" "$files"
  done
}

guard_snapshot() {      # <state.json> <label>=<path>...
  local state=$1; shift
  [ $# -gt 0 ] || { echo "[guard] guard_snapshot needs at least one label=path" >&2; return 2; }
  local t0 probe; t0=$(date +%s.%N)
  probe=$(_guard_probe_all "$@")
  GUARD_SPEC="$*" GUARD_PROBE="$probe" GUARD_T0="$t0" GUARD_PRUNE_ENV="${GUARD_PRUNE:-}" \
  python3 - "$state" <<'PY' || return 2
import json, os, sys, time
state = sys.argv[1]
trees = []
bad_list = []
for line in os.environ["GUARD_PROBE"].splitlines():
    if not line.strip(): continue
    label, path, meta, src, head, files = line.split("\t")
    # readers of the state file (guard_annotate, a cost pass) use label/path/src_sha/meta_sha/git_head
    t = {"label": label, "path": path, "meta_sha": meta, "src_sha": src, "git_head": head}
    t["mode"] = "files" if files and files != "-" else "dir"
    t["files"] = sorted({f for f in files.split(",") if f}) if t["mode"] == "files" else None
    if t["mode"] == "files":
        # guard_verify rebuilds the spec from this record and re-splits it on whitespace; an entry
        # with a space (or a comma, the list's own separator) would silently split into two trees
        bad = [f for f in t["files"] if any(c.isspace() for c in f)]
        if bad: bad_list.append((label, bad))
    trees.append(t)
rec = {
  "what": "identity of every agent tree this run bind-mounts, taken before the run started",
  "why": "a bind-mounted clone edited mid-run changes the agent between items",
  "digest": {"meta_sha": "sha256 of '<relpath> <size> <mtime_ns>' over the tree, .git excluded",
             "src_sha": "sha256 over the CONTENTS of *.py/*.sh/*.yaml/*.yml/*.json/*.toml/*.cfg/*.txt "
                        "under 2MB, venvs/site-packages/node_modules/caches pruned",
             "format": "every digest is <sha>:<file_count>:<walk_error_lines>; a shrinking count or a "
                       "non-zero error count makes a check INCONCLUSIVE **only when the digest "
                       "itself did not move**; guard_verify ends `1 if diffs else (3 if "
                       "inconclusive else 0)`, so when an error also changes the digest -- an "
                       "unreadable file is the ordinary case -- the check is DIRTY, not inconclusive",
             "git_head": "git rev-parse HEAD; every clone carries its patches UNCOMMITTED, so this "
                         "alone proves nothing -- src_sha is the load-bearing field"},
  "scope": ("a tree with mode=files is fingerprinted as ONLY the paths in its files list, relative to "
            "path; a tree with mode=dir is fingerprinted as everything under path. files mode is for a "
            "folder that holds the scripts of several agents, where digesting the whole directory "
            "would let an edit for one agent mark another agent's run dirty"),
  "pruned": os.environ.get("GUARD_PRUNE_ENV", "").split(),
  "spec": os.environ["GUARD_SPEC"].split(),
  "taken_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
  "probe_seconds": round(time.time() - float(os.environ["GUARD_T0"]), 3),
  "trees": trees, "checks": 0, "dirty": False, "changes": [],
}
tmp = state + ".tmp"; json.dump(rec, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, state)
miss = [t["label"] for t in trees if t["meta_sha"].startswith("MISSING")]
def count(v):
    p = str(v).split(":"); return int(p[1]) if len(p) > 2 and p[1].isdigit() else -1
empty = [t["label"] for t in trees if t["label"] not in miss and count(t["meta_sha"]) == 0]
# a files-list tree whose every named path is absent digests a constant, so count() alone would not
# catch it; that is a typo'd list, and a guard over nothing is the vacuous pass this refuses
for t in trees:
    if t["mode"] == "files" and t["label"] not in miss and t["files"] \
       and not any(os.path.exists(os.path.join(t["path"], f)) for f in t["files"]):
        empty.append(t["label"])
    if t["mode"] == "files" and not t["files"]:
        empty.append(t["label"])
print("[guard] snapshot of %d tree(s) in %.2fs -> %s%s"
      % (len(trees), rec["probe_seconds"], state,
         ("   MISSING: " + ",".join(miss)) if miss else ""))
for t in trees:
    print("[guard]   %-10s %s\n[guard]     src=%s  meta=%s  head=%s  files=%d  mode=%s"
          % (t["label"], t["path"], t["src_sha"][:20], t["meta_sha"][:20], t["git_head"][:12],
             count(t["meta_sha"]), t["mode"]))
    if t["mode"] == "files":
        print("[guard]     scope: ONLY these %d path(s), nothing else under that directory:" % len(t["files"]))
        for f in t["files"]:
            print("[guard]       %s%s" % (f, "" if os.path.exists(os.path.join(t["path"], f)) else "   (ABSENT -- its appearance would read DIRTY)"))
if bad_list:
    for label, bad in bad_list:
        print("[guard] REFUSING: tree %s names %s -- a file-list entry must not contain whitespace, "
              "because guard_verify re-splits the spec on whitespace" % (label, bad))
    sys.exit(2)
if miss or empty:
    print("[guard] REFUSING: %s -- an agent tree that digests nothing cannot be guarded, and a guard "
          "that would pass vacuously is worse than none" % ("missing: %s" % ",".join(miss) if miss else "0 files in: %s" % ",".join(empty)))
    sys.exit(2)
PY
}

guard_verify() {        # <state.json> [<tag>] -> 0 unchanged, 1 CHANGED, 3 inconclusive, 2 no snapshot
  local state=$1 tag=${2:-check}
  [ -f "$state" ] || { echo "[guard] no snapshot at $state" >&2; return 2; }
  local spec probe probe2
  # THE SPEC IS REBUILT FROM THE TREES, NOT COPIED FROM rec['spec']. rec['spec'] is kept verbatim for
  # readers, but a re-check must probe exactly the scope the snapshot took, and for a mode=files tree
  # that scope lives in trees[].files. A verify that fell back to the bare path would digest the whole
  # directory again and re-create the very over-firing this mode exists to stop.
  spec=$(python3 - "$state" <<'PYS'
import json, sys
rec = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
for t in rec.get("trees", []):
    tok = "%s=%s" % (t["label"], t["path"])
    if t.get("mode") == "files" and t.get("files"):
        tok += "|" + ",".join(t["files"])
    out.append(tok)
# an old state file written before file-list mode has no trees[].mode: fall back to its own spec
print(" ".join(out) if out else " ".join(rec.get("spec", [])))
PYS
) || return 2
  # the snapshot's prune list, so a verify from the watcher subshell or from a later shell prunes
  # exactly what the snapshot pruned (a verify that pruned less would report the run's own writes)
  GUARD_PRUNE=$(python3 -c "import json,sys;print(' '.join(json.load(open(sys.argv[1])).get('pruned',[])))" "$state")
  export GUARD_PRUNE
  : > "${state}.busy"
  # shellcheck disable=SC2086
  probe=$(_guard_probe_all $spec)
  # A SECOND PROBE, ALWAYS, AND THE TWO MUST AGREE BEFORE ANYTHING IS CALLED A CHANGE.
  # A real edit persists across two walks seconds apart; a lost directory or a swallowed I/O error
  # does not. This is what keeps the alarm believable on a loaded machine.
  sleep 2
  # shellcheck disable=SC2086
  probe2=$(_guard_probe_all $spec)
  GUARD_PROBE="$probe" GUARD_PROBE2="$probe2" GUARD_TAG="$tag" python3 - "$state" <<'PYV'
import json, os, sys, time

def parse(blob):
    d = {}
    for line in blob.splitlines():
        if not line.strip(): continue
        label, path, meta, src, head, files = line.split("\t")
        d[label] = {"label": label, "path": path, "meta_sha": meta, "src_sha": src,
                    "git_head": head, "files": files}
    return d

state = sys.argv[1]
rec = json.load(open(state, encoding="utf-8"))
now, now2 = parse(os.environ["GUARD_PROBE"]), parse(os.environ["GUARD_PROBE2"])
FIELDS = ("meta_sha", "src_sha", "git_head")

def split(v):
    parts = str(v).split(":")
    return (parts[0], int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else -1,
            int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0)

diffs, inconclusive = [], []
for t in rec["trees"]:
    n, n2 = now.get(t["label"]), now2.get(t["label"])
    if n is None or n2 is None:
        inconclusive.append({"tree": t["label"], "why": "the tree did not probe at all"}); continue
    # walk errors, or a listing that lost files, means "could not tell", not "changed"
    for f in ("meta_sha", "src_sha"):
        _, c_old, _ = split(t[f]); _, c_new, e_new = split(n[f])
        if e_new:
            inconclusive.append({"tree": t["label"], "field": f,
                                 "why": "the walk reported %d error line(s); the digest is not trustworthy" % e_new})
        elif c_new < c_old:
            inconclusive.append({"tree": t["label"], "field": f,
                                 "why": "the listing lost files (%d -> %d) with no error; a truncated walk, not an edit"
                                        % (c_old, c_new)})
    for f in FIELDS:
        if n[f] != t[f]:
            if n2[f] != n[f]:
                inconclusive.append({"tree": t["label"], "field": f,
                                     "why": "two probes 2s apart disagree (%s then %s); transient, not an edit"
                                            % (str(n[f])[:16], str(n2[f])[:16])})
            else:
                diffs.append({"tree": t["label"], "path": t["path"], "field": f,
                              "was": t[f], "now": n[f]})

rec["checks"] = rec.get("checks", 0) + 1
rec["last_check_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
if inconclusive:
    rec.setdefault("inconclusive", []).append(
        {"at": rec["last_check_at"], "tag": os.environ.get("GUARD_TAG", "check"), "reasons": inconclusive})
if diffs:
    rec["dirty"] = True
    rec.setdefault("changes", []).append(
        {"at": rec["last_check_at"], "tag": os.environ.get("GUARD_TAG", "check"), "diffs": diffs})
    # the baseline moves forward so one edit is reported once, not on every later poll
    for t in rec["trees"]:
        n = now.get(t["label"])
        if n: t.update({k: n[k] for k in FIELDS})
tmp = state + ".tmp"; json.dump(rec, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, state)

if diffs:
    print("")
    print("!" * 82)
    print("!! [guard] THE MOUNTED AGENT CHANGED WHILE THIS RUN WAS ALIVE (%s)"
          % os.environ.get("GUARD_TAG", "check"))
    for d in diffs:
        print("!!   tree=%s (%s)" % (d["tree"], d["path"]))
        print("!!     %-8s %s  ->  %s" % (d["field"], str(d.get("was"))[:24], str(d.get("now"))[:24]))
    print("!! THE ITEMS BEFORE AND AFTER THIS POINT DID NOT RUN THE SAME AGENT.")
    print("!! Confirmed by two probes 2s apart. This run is DIRTY in %s" % state)
    print("!! and must not be reported as one build.")
    print("!" * 82)
    print("")
if inconclusive:
    for r in inconclusive:
        print("[guard] INCONCLUSIVE tree=%s %s: %s" % (r["tree"], r.get("field", "-"), r["why"]))
sys.exit(1 if diffs else (3 if inconclusive else 0))
PYV
  local vrc=$?
  rm -f "${state}.busy"
  return $vrc
}

guard_watch() {         # <state.json> <pid> [<interval_s>] -> prints the watcher pid
  # Polls while <pid> lives so a mid-run edit is caught WITH A TIMESTAMP instead of only at the end:
  # at the default interval this names the five-minute window it happened in. The caller records
  # the printed pid and kills it by that pid, never by pattern.
  local state=$1 pid=$2 iv=${3:-${GUARD_INTERVAL:-300}}
  ( while kill -0 "$pid" 2>/dev/null; do
      sleep "$iv"
      kill -0 "$pid" 2>/dev/null || break
      echo "--- $(date +%FT%T) poll"
      guard_verify "$state" "mid-run"; echo "rc=$?"
    done ) >> "${state%.json}.watch.log" 2>&1 &
  echo $!
}

guard_is_dirty() {      # <state.json> -> 0 if dirty
  python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('dirty') else 1)" "$1" 2>/dev/null
}

guard_json() { cat "$1" 2>/dev/null; }

# ------------------------------------------------------------------------------- the paid-item count
paid_snapshot() {       # <paid.json> <ids_csv> <record_path_template with {id}>
  python3 - "$1" "$2" "$3" <<'PY'
import json, os, sys, time
out, ids_csv, tmpl = sys.argv[1], sys.argv[2], sys.argv[3]
import glob, re
ids = [i.strip() for i in ids_csv.split(",") if i.strip()]
def fill(t, i):        # {id} or {id:06d}
    return re.sub(r"\{id(:[^}]*)?\}", lambda m: format(int(i), m.group(1)[1:]) if m.group(1) else i, t)
def probe(path):       # a glob matches by glob; the stat is the newest match, the size the sum
    ps = glob.glob(path) if any(c in path for c in "*?[") else [path]
    sts = []
    for q in ps:
        try: sts.append(os.stat(q))
        except FileNotFoundError: pass
    if not sts: return {"exists": False}
    return {"exists": True, "mtime_ns": max(x.st_mtime_ns for x in sts), "size": sum(x.st_size for x in sts)}
before = {i: probe(fill(tmpl, i)) for i in ids}
json.dump({"record_template": tmpl, "ids": ids, "k_requested": len(ids),
           "k_preexisting": sum(1 for v in before.values() if v["exists"]),
           "before": before, "snapshot_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
          open(out, "w", encoding="utf-8"), indent=1)
print("[paid] %d id(s) requested, %d record(s) already present and resumable -> %s"
      % (len(ids), sum(1 for v in before.values() if v["exists"]), out))
PY
}

paid_report() {         # <paid.json> [<extra json object>] -> rewrites and prints it
  python3 - "$1" "${2:-{\}}" <<'PY'
import json, os, sys, time
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
tmpl = d["record_template"]; before = d["before"]
import glob, re
def fill(t, i):
    return re.sub(r"\{id(:[^}]*)?\}", lambda m: format(int(i), m.group(1)[1:]) if m.group(1) else i, t)
def probe(path):
    ps = glob.glob(path) if any(c in path for c in "*?[") else [path]
    sts = []
    for q in ps:
        try: sts.append(os.stat(q))
        except FileNotFoundError: pass
    if not sts: return {"exists": False}
    return {"exists": True, "mtime_ns": max(x.st_mtime_ns for x in sts), "size": sum(x.st_size for x in sts)}
paid, skipped, missing = [], [], []
for i in d["ids"]:
    b = before.get(i, {"exists": False})
    a = probe(fill(tmpl, i))
    if not a["exists"]:
        missing.append(i); continue
    if not b.get("exists") or a["mtime_ns"] != b.get("mtime_ns") or a["size"] != b.get("size"):
        paid.append(i)
    else:
        skipped.append(i)
try:
    extra = json.loads(sys.argv[2]) or {}
except Exception:
    extra = {}
d.update({
  "k_paid": len(paid), "ids_paid": paid,
  "k_skipped_resumed": len(skipped), "ids_skipped_resumed": skipped,
  "k_no_record": len(missing), "ids_no_record": missing,
  "reported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
  "how": ("an id counts as PAID when its record file did not exist before this run, or its mtime/size "
          "changed during it; an id whose record is byte-for-byte the one that was there counts as "
          "resumed and this run paid nothing for it"),
  "use": ("cost per item is cost_usd / k_paid, NEVER cost_usd / k_requested: a run that resumed 3 "
          "of 10 ids paid for 7, and dividing its cost by 10 understates the price of an item"),
})
d.update(extra)
d.pop("before", None)
json.dump(d, open(p, "w", encoding="utf-8"), indent=1)
print("[paid] requested %d | executed (paid) this run %d | resumed %d | no record %d"
      % (d["k_requested"], d["k_paid"], d["k_skipped_resumed"], d["k_no_record"]))
print(json.dumps({k: d[k] for k in ("k_requested", "k_paid", "k_skipped_resumed", "k_no_record",
                                    "ids_paid", "ids_skipped_resumed")}))
PY
}

# ------------------------------------------------------------------ the wrappers a run script calls
guard_begin() {         # <run_stem> <label>=<path>...  -> GUARD_STATE; the run script refuses if it fails
  GUARD_STATE="$1.clone_guard.json"; shift
  guard_snapshot "$GUARD_STATE" "$@" \
    || { echo "refusing: could not snapshot the mounted trees into $GUARD_STATE"; exit 5; }
}

guard_start() {         # <pid> -> GUARD_WATCH_PID (killed later by THIS pid, never by pattern)
  GUARD_WATCH_PID=$(guard_watch "$GUARD_STATE" "$1")
  echo "[guard] watching the mounted trees every ${GUARD_INTERVAL:-300}s while pid $1 lives" \
       "(watcher pid $GUARD_WATCH_PID; log ${GUARD_STATE%.json}.watch.log)"
}

guard_check() {         # [<tag>] -> a check right now, e.g. between two items; GUARD_LAST_RC
  guard_verify "$GUARD_STATE" "${1:-check}"; GUARD_LAST_RC=$?
  return 0
}

guard_end() {           # -> GUARD_RC: 0 clean, 1 DIRTY at any point of the run, 3 final check inconclusive
  local i
  [ -n "${GUARD_WATCH_PID:-}" ] && kill "$GUARD_WATCH_PID" 2>/dev/null
  # a verify the watcher had already started keeps running after the kill; let it finish writing
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do [ -e "${GUARD_STATE}.busy" ] || break; sleep 1; done
  guard_verify "$GUARD_STATE" final; GUARD_RC=$?
  # an edit the WATCHER caught moved the baseline forward, so the final check alone would read clean
  if guard_is_dirty "$GUARD_STATE"; then GUARD_RC=1; fi
  echo "[guard] final: $( [ "$GUARD_RC" = 0 ] && echo "clean -- every mounted tree is what it was at launch" \
                         || { [ "$GUARD_RC" = 1 ] && echo "DIRTY -- see $GUARD_STATE" || echo "INCONCLUSIVE -- see $GUARD_STATE"; } )"
  return 0
}

paid_begin() {          # <run_stem> <ids_csv> <record_template> -> PAID_STATE
  PAID_STATE="$1.paid_items.json"
  paid_snapshot "$PAID_STATE" "$2" "$3" \
    || { echo "refusing: could not record the paid-item baseline in $PAID_STATE"; exit 5; }
}

paid_end() {            # [<extra_json>] -> rewrites PAID_STATE, prints it, sets K_PAID
  paid_report "$PAID_STATE" "${1:-{\}}" > "${PAID_STATE%.json}.out" 2>&1; cat "${PAID_STATE%.json}.out"
  K_PAID=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('k_paid',''))" "$PAID_STATE" 2>/dev/null)
  return 0
}

paid_declare() {        # <run_stem> <k_requested> <ids_csv> <why nothing can be resumed> [<executed_count>]
  # For a run script with no per-id record file to compare: a fresh run directory that is refused if
  # it exists, --no_resume, or --force_*_from_scratch. k_paid is then k_requested, UNLESS the
  # run script measured how many items actually finished (a capped or killed run executes fewer).
  PAID_STATE="$1.paid_items.json"
  python3 - "$PAID_STATE" "$2" "$3" "$4" "${5:-}" <<'PY'
import json, os, sys, time
out, k, ids_csv, why, executed = sys.argv[1:6]
ids = [i for i in ids_csv.split(",") if i.strip()]
k = int(k); n = int(executed) if executed.strip() else k
d = {"k_requested": k, "ids": ids, "resumes": False, "why_no_resume": why,
     "k_paid": min(n, k), "ids_paid": ids if n >= k else None, "k_skipped_resumed": 0,
     "ids_skipped_resumed": [], "k_executed_measured": (n if executed.strip() else None),
     "how": ("this run cannot skip an id, so every requested item was executed unless the run "
             "stopped early; k_paid is the measured count where the run script could count, else k"),
     "use": "cost per item is cost_usd / k_paid",
     "reported_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
tmp = out + ".tmp"; json.dump(d, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, out)
print("[paid] requested %d | executed (paid) %d | resumed 0 (this run does not resume: %s)" % (k, d["k_paid"], why))
PY
  K_PAID=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('k_paid',''))" "$PAID_STATE" 2>/dev/null)
  return 0
}

guard_annotate() {      # <metrics.json> [<extra_json>] -> merges the guard + paid records into the run's own record
  GUARD_STATE_="${GUARD_STATE:-}" PAID_STATE_="${PAID_STATE:-}" python3 - "$1" "${2:-{\}}" <<'PY'
import json, os, sys, time
mpath, extra = sys.argv[1], sys.argv[2]
def load(p):
    try: return json.load(open(p, encoding="utf-8"))
    except Exception as e: return {"error": "%s: %s" % (type(e).__name__, e)} if p else None
m = load(mpath) if os.path.exists(mpath) else {}
if not isinstance(m, dict): m = {"_original": m}
try: ex = json.loads(extra) or {}
except Exception: ex = {}
g = load(os.environ.get("GUARD_STATE_")) if os.environ.get("GUARD_STATE_") else None
p = load(os.environ.get("PAID_STATE_")) if os.environ.get("PAID_STATE_") else None
if g is not None:
    m["clone_guard"] = {"dirty": bool(g.get("dirty")), "checks": g.get("checks"), "state_file": os.environ["GUARD_STATE_"],
                        # mode/files travel with the tree: a reader of the RUN's own record must be able
                        # to see that a folder was fingerprinted as named paths and not as the whole
                        # directory, without going back to the state file
                        "trees": [{"label": t.get("label"), "path": t.get("path"), "src_sha": t.get("src_sha"),
                                   "git_head": t.get("git_head"), "mode": t.get("mode"),
                                   "files": t.get("files")} for t in g.get("trees", [])],
                        "scope": g.get("scope"),
                        "changes": g.get("changes", []), "inconclusive": g.get("inconclusive", []),
                        "meaning": ("dirty=true: a bind-mounted agent tree changed while the run was alive, so "
                                    "the items before and after the timestamp in changes did not run the same build")}
if p is not None:
    keys = ("k_requested", "k_paid", "k_skipped_resumed", "ids_paid", "ids_skipped_resumed", "k_no_record",
            "ids_no_record", "resumes", "why_no_resume", "k_executed_measured", "how")
    m["paid_items"] = {k: p.get(k) for k in keys if k in p}
    m["paid_items"]["state_file"] = os.environ["PAID_STATE_"]
    kp = p.get("k_paid")
    cost = m.get("cost_usd")
    if cost is None and isinstance(m.get("metered"), dict): cost = m["metered"].get("cost_usd")
    if cost is None and isinstance(m.get("usage"), dict): cost = m["usage"].get("cost_usd")
    if isinstance(cost, (int, float)) and kp:
        m["cost_usd_per_paid_item"] = round(cost / kp, 4)
        m["cost_usd_per_item_denominator"] = "k_paid = %d (items this run executed), not k_requested = %s" % (kp, p.get("k_requested"))
    elif isinstance(cost, (int, float)):
        m["cost_usd_per_paid_item"] = None
        m["cost_usd_per_item_denominator"] = "undefined: this run executed no item"
    over_k = [k for k in ("cost_usd_per_item", "cost_per_query_usd", "cost_usd_per_instance", "cost_per_question",
                          "cost_per_new_query", "usd_per_instance") if k in m]
    if over_k:
        m["per_item_fields_over_k_requested_DO_NOT_PUBLISH"] = over_k
m.update(ex)
m["guard_annotated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
tmp = mpath + ".tmp"; json.dump(m, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, mpath)
print("[guard] annotated %s: clone_guard.dirty=%s paid k_paid=%s/%s cost_usd_per_paid_item=%s"
      % (mpath, (m.get("clone_guard") or {}).get("dirty"), (m.get("paid_items") or {}).get("k_paid"),
         (m.get("paid_items") or {}).get("k_requested"), m.get("cost_usd_per_paid_item")))
PY
}

guard_exit() {          # <rc> [<score_rc>] [<effort_rc>] -> never returns
  local rc=${1:-0} score_rc=${2:-0} effort_rc=${3:-0}
  if [ "${GUARD_RC:-0}" = 1 ]; then
    echo "[guard] THIS RUN IS DIRTY: see ${GUARD_STATE:-<no state>}. Its items did not all run the same agent build."
    echo "[guard] Exiting 12 so nothing downstream reads this as a clean run (the agent's own exit was $rc)."
    exit 12
  fi
  [ "${GUARD_RC:-0}" = 3 ] && echo "[guard] the final check was INCONCLUSIVE (see ${GUARD_STATE:-?}); the run is not marked dirty"
  if [ "$rc" = 0 ] && [ "$score_rc" != 0 ]; then
    echo "[score] the agent exited 0 but SCORING FAILED (exit $score_rc). Exiting 13: this run has no number yet."
    exit 13
  fi
  if [ "$rc" = 0 ] && [ "$effort_rc" != 0 ]; then
    echo "[effort] the agent exited 0 but the reasoning-effort audit failed (exit $effort_rc). Exiting 14."
    exit 14
  fi
  exit "$rc"
}

meter_cost_usd() {      # <usage.jsonl> -> cost_usd from the meter's own --summary, or "null" -- ONE line, always
  # No `|| echo null` after the pipe: under a caller's `set -o pipefail` the meter's non-zero status on
  # a missing log would make both fallbacks fire and the caller would receive "null\nnull".
  local f=$1 out
  [ -f "$f" ] || { echo null; return 0; }
  out=$(python3 "$PATCH_GUARD_DIR/usage_meter.py" --summary "$f" 2>/dev/null \
        | python3 -c 'import json,sys
try:
    v = json.load(sys.stdin).get("cost_usd"); print("null" if v is None else v)
except Exception:
    print("null")' 2>/dev/null)
  out=${out%%$'\n'*}
  echo "${out:-null}"
}

# ------------------------------------------------------------------- the scoring interpreter, pinned
# WHY. A scoring step run with a bare `python3` dies when that interpreter lacks a module the
# benchmark's evaluator imports (sympy, pandas, ...), and when its output is piped through `tail` the
# exit status is tail's, so the run neither stops nor changes its exit code. A run script must pin
# an interpreter that can actually import the evaluator, must prove it BEFORE the paid run starts,
# and must not report success when the score step died.
#
#   score_interpreter <slug> [candidate ...] -> prints the first candidate that imports
#                                               benchmarks/<slug>/evaluator.py; exit 1 and a report
#                                               if none does. Default candidates: $SCORE_PY, python3.
score_interpreter() {
  local spec=$1; shift
  local cands=("$@") p rc
  if [ ${#cands[@]} -eq 0 ]; then
    [ -n "${SCORE_PY:-}" ] && cands+=("$SCORE_PY")
    cands+=("$(command -v python3)")
  fi
  local specs_dir=$COMPARE_REPO/benchmarks
  local report=""
  for p in "${cands[@]}"; do
    [ -x "$p" ] || { report="$report
  $p: not executable"; continue; }
    out=$("$p" - "$specs_dir/$spec" <<'PYIMP' 2>&1
import importlib.util, sys
from pathlib import Path
d = Path(sys.argv[1])
sys.path.insert(0, str(d))
sp = importlib.util.spec_from_file_location("evaluator_preflight", d / "evaluator.py")
m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
print("ok")
PYIMP
); rc=$?
    if [ $rc = 0 ]; then echo "$p"; return 0; fi
    report="$report
  $p: $(printf '%s' "$out" | tail -1)"
  done
  echo "refusing: no interpreter can import benchmarks/$spec/evaluator.py, so this run could not be scored:$report" >&2
  echo "          Set SCORE_PY to one that can, or install the missing module there." >&2
  return 1
}
