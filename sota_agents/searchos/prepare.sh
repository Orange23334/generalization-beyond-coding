#!/usr/bin/env bash
# Host-side preparation of a SearchOS run on GISA, done before the sandbox starts.
#
#     prepare.sh --benchmark gisa --ids <ids.json> --out <run dir>
#
# Called by `python -m compare sota run searchos gisa` (recipe.yaml: entry.prepare). Needs AGENT_DIR
# (the patched clone), AGENT_VENV (its Python environment) and the variables of compare/env.sh; the
# runner sets them. Makes no model call. It writes <out>/mounts.txt, one bind mount per line
# (SRC:DST[:ro]); the runner hands exactly these to the sandbox (recipe.yaml: mounts) and starts it
# on the image of recipe.yaml: run_image. The same by hand (HARBOR_MOUNTS of
# compare/metering/probe.sh takes the mounts space-separated):
#
#     bash prepare.sh --benchmark gisa --ids ids.json --out "$RUN"
#     HARBOR_SANDBOX=1 RUN_IMAGE=searchos-sandbox:py312-chromium-pw1.63.0 \
#     HARBOR_MOUNTS="$(tr '\n' ' ' < "$RUN/mounts.txt")" ... probe.sh ... \
#         "bash <this folder>/run.sh --benchmark gisa --ids ids.json --out $RUN"
#
# WHY THE RUN IS SPLIT. GISA's gold is inside the SearchOS clone, and not only under
# datasets/GISA/answer/: every row of datasets/GISA/gisa.jsonl carries the full `answer` and the
# annotator's `trace` inline, the same files are committed (so they are recoverable from .git), and
# SearchOS executes model-written Python. So the agent runs against a sanitised copy of the questions and
# EMPTY gold stubs, with datasets/, .git, eval_results/ and .env of the clone masked by empty mounts;
# scoring happens afterwards, outside the sandbox (score.py).
#
# What it writes into <run dir>:
#   ids.json                    the instance indices given and the GISA ids they map to
#   inputs/gisa_probe.jsonl     the questions: id, question, answer_type, question_type, topic only
#   inputs/gold_stub/<id>.csv   empty files (SearchOS skips a question without a gold file)
#   inputs/role_map.json        the per-role model map, from searchos_sf_profiles.py --map
#   inputs/empty_*              the empty masks
#   inputs/env.sh               the settings run.sh needs inside the sandbox (locations, model names,
#                               switches; no key)
#   mounts.txt                  the mounts of the sandbox
#   skills_library/             a writable copy of searchos/skills/library (a session may add access
#                               skills to it at its end; the clone is mounted read-only)
set -u
BENCH=""; IDS=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) BENCH=$2; shift 2;;
    --ids)       IDS=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "prepare.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$BENCH" = gisa ] || { echo "prepare.sh: this recipe runs gisa only (got '$BENCH')" >&2; exit 2; }
[ -f "$IDS" ] && [ -n "$OUT" ] || { echo "usage: prepare.sh --benchmark gisa --ids <ids.json> --out <dir>" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"
: "${AGENT_DIR:?AGENT_DIR (the patched SearchOS clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the clone) is not set}"
CLONE=$AGENT_DIR
HEAD_SHA=31d9e4248f0256347f208a67346a0e7931553e81
# The two models and the effort. The generator owns the derivation of which roles may be on the small
# model; these are the values it is given.
BACKBONE=${SEARCHOS_BACKBONE:-$BACKBONE_MODEL}
SMALL_BACKBONE=${SEARCHOS_SMALL_BACKBONE:-$SMALL_MODEL}
EFFORT=${SEARCHOS_REASONING_EFFORT:-}; EFFORT=${EFFORT:-medium}      # empty means medium
case "$EFFORT" in low|medium|high) ;; *) echo "refusing: SEARCHOS_REASONING_EFFORT=$EFFORT (low|medium|high; empty=medium)" >&2; exit 5;; esac

# ------------------------------------------------------------------ the client under test
# Checked by BEHAVIOUR (markers of the patched code), so that a superseded or partly applied patch
# cannot pass.
test -d "$CLONE" || { echo "refusing: no clone at $CLONE" >&2; exit 2; }
if [ -d "$CLONE/.git" ]; then
  test "$(git -C "$CLONE" rev-parse HEAD)" = "$HEAD_SHA" || { echo "refusing: $CLONE is not at $HEAD_SHA" >&2; exit 5; }
fi
test -f "$CLONE/searchos/tools/simple_browser/search/provider_websearch.py" \
  && grep -q '"provider_websearch"' "$CLONE/searchos/tools/simple_browser/search/__init__.py" \
  || { echo "refusing: patch 0001 not applied (provider_websearch is not registered)" >&2; exit 5; }
test "$(grep -c 'resolve_profile(role).temperature is not None' "$CLONE/eval/preprocess.py")" = 2 \
  || { echo "refusing: patch 0002 not applied (eval/preprocess.py still binds temperature unconditionally)" >&2; exit 5; }
grep -q '_PASSTHROUGH_BLOCKS = {"text", "reasoning"}' "$CLONE/searchos/config/models.py" \
  || { echo "refusing: patch 0003 not applied (reasoning blocks would not flatten)" >&2; exit 5; }
# 0004 decides whether SearchOS's own token counter reads zero on the Responses route.
grep -q 'usage_metadata' "$CLONE/searchos/util/token_tracker.py" \
  || { echo "refusing: patch 0004 not applied (token usage would read zero on /responses)" >&2; exit 5; }
test -x "$AGENT_VENV/bin/python" || { echo "refusing: $AGENT_VENV/bin/python is missing" >&2; exit 5; }
test -s "$CLONE/datasets/GISA/gisa.jsonl" || { echo "refusing: $CLONE/datasets/GISA/gisa.jsonl is missing" >&2; exit 5; }

for p in "$OUT/inputs" "$OUT/out" "$OUT/skills_library" "$OUT/ids.json"; do
  test ! -e "$p" || { echo "refusing: $p exists (use a new run directory)" >&2; exit 3; }
done
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || exit 5
mkdir -p "$OUT/inputs/gold_stub" "$OUT/inputs/empty_datasets" "$OUT/inputs/empty_git" "$OUT/inputs/empty_results" || exit 5
# The clone's .env, if there is one, is masked by an empty file: it may hold the endpoint's URL and
# key, and model-written code that read it could call the endpoint directly, past the usage meter.
: > "$OUT/inputs/empty.env"

# ------------------------------------------------------------------ ids, and the sanitised questions
# The id space is the benchmark's instance index. SearchOS names its samples by GISA's own id, which
# runs 1..400 with gaps over 373 rows, so index i is the i-th LINE of gisa.jsonl.
GISA_IDS=$("$AGENT_VENV/bin/python" - "$IDS" "$CLONE" "$OUT" <<'PY'
import json, pathlib, sys
ids_file, clone, run = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(ids_file))
picked = [int(i) for i in (d["ids"] if isinstance(d, dict) else d)]
assert picked and len(picked) == len(set(picked)), "ids must be a non-empty list without repeats"
rows = [json.loads(l) for l in open(f"{clone}/datasets/GISA/gisa.jsonl", encoding="utf-8") if l.strip()]
assert len(rows) == 373, f"gisa.jsonl has {len(rows)} rows, expected 373"
# When the ids file carries the strata of the draw, each index is checked against its gisa.jsonl line.
strata = {e["index"]: e for e in d.get("ids_with_strata", [])} if isinstance(d, dict) else {}
out, ids = [], []
for idx in picked:
    assert 0 <= idx < len(rows), f"index {idx} outside 0..{len(rows) - 1}"
    row = rows[idx]
    if idx in strata:
        want = strata[idx]
        got = (row.get("question_type"), row.get("answer_type"), row.get("topic"))
        exp = (want["question_type"], want["answer_type"], want["topic"])
        assert got == exp, f"index {idx}: the ids file says {exp}, gisa.jsonl line says {got}"
    # SANITISED: `answer` (the gold) and `trace` (the annotator's own query/click stream, which names
    # the sources the answer came from) are dropped. eval/benchmarks/gisa.py reads only these five.
    out.append({key: row[key] for key in ("id", "question", "answer_type", "question_type", "topic")})
    ids.append(str(row["id"]))
json.dump({"k": len(picked), "harbor_indices": picked, "gisa_ids": ids},
          open(pathlib.Path(run) / "ids.json", "w"), ensure_ascii=False, indent=1)
p = pathlib.Path(run) / "inputs"
(p / "gisa_probe.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
leaked = [key for o in out for key in o if key in ("answer", "trace")]
assert not leaked, "sanitiser let a gold field through"
# load_samples() skips any sample without <gold-dir>/<id>.csv, so the stubs must exist. They are
# EMPTY: with --no-column-hints nothing reads their contents, and an empty file carries no gold.
for i in ids:
    (p / "gold_stub" / f"{i}.csv").write_text("", encoding="utf-8")
print(",".join(ids))
PY
) || { echo "refusing: id mapping / sanitiser failed" >&2; exit 6; }
echo "[gisa] $(echo "$GISA_IDS" | tr ',' '\n' | wc -l) question(s); GISA ids $GISA_IDS" >&2
# The sanitiser's own check, run against the file it just wrote AND against an unsanitised line, so
# that a pass means the check can fail.
grep -q '"answer"' "$OUT/inputs/gisa_probe.jsonl" && { echo "refusing: the question file carries gold" >&2; exit 6; }
head -1 "$CLONE/datasets/GISA/gisa.jsonl" | grep -q '"answer"' \
  || { echo "refusing: the gold-detection pattern matches nothing even in an unsanitised row -- the check is vacuous" >&2; exit 6; }

# ------------------------------------------------------------------ the per-role model map
# Built here, from the same clone the sandbox will mount, with PYTHONDONTWRITEBYTECODE=1 so that
# reading the configuration leaves no .pyc in the clone. --map needs no endpoint and makes no call.
# env -u strips endpoint variables the shell may carry, so nothing but the values below decides the map.
( cd "$CLONE" && env -u OPENAI_BASE_URL -u SF_PROFILES -u SF_PROVIDER -u SF_ROLES \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH= \
    SEARCHOS_BACKBONE="$BACKBONE" SEARCHOS_SMALL_BACKBONE="$SMALL_BACKBONE" \
    SEARCHOS_REASONING_EFFORT="$EFFORT" \
    "$AGENT_VENV/bin/python" "$HERE/searchos_sf_profiles.py" --map ) > "$OUT/inputs/role_map.json" \
  || { echo "refusing: the profile generator would not produce a role map (see its message above)" >&2; exit 5; }
# A second, independent check of the file just written: only upstream's small-model roles may be on
# the small model.
"$AGENT_VENV/bin/python" - "$OUT/inputs/role_map.json" "$BACKBONE" "$SMALL_BACKBONE" "$EFFORT" >&2 <<'PY' || exit 5
import json, sys
path, big, small, effort = sys.argv[1:5]
m = json.load(open(path, encoding="utf-8"))
roles, meta = m["roles"], m["meta"]
PINNED = {"extraction", "alias_resolver", "skill_runtime", "synthesis"}   # upstream's paper and profiles.py
bad = []
if meta["backbone"] != big or meta["small_backbone"] != small:
    bad.append(f"the map names {meta['backbone']}/{meta['small_backbone']}, this script {big}/{small}")
if len(roles) != 11:
    bad.append(f"{len(roles)} roles in the map, upstream ROLE_NAMES has 11")
for r, v in roles.items():
    if v["model"] not in (big, small):
        bad.append(f"{r} -> {v['model']}, neither model")
    if v["reasoning_effort"] != effort:
        bad.append(f"{r} carries effort {v['reasoning_effort']}, not {effort}")
if small != big:
    on_small = {r for r, v in roles.items() if v["model"] == small}
    if on_small != PINNED:
        bad.append(f"on the small model: {sorted(on_small)}; upstream's small-model set is {sorted(PINNED)}")
if bad:
    print("refusing: the role map is not the expected mapping:", file=sys.stderr)
    for b in bad:
        print("   " + b, file=sys.stderr)
    raise SystemExit(5)
for r, v in sorted(roles.items(), key=lambda kv: (not kv[1]["small_tier"], kv[0])):
    print(f"[gisa]   {r:<15} {v['profile']:<18} {v['model']:<26} effort={v['reasoning_effort']} "
          f"max_tokens={v['max_tokens']} temperature={v['temperature']} (upstream {v['upstream_model']})")
print(f"[gisa]   small tier = {meta['small_roles']} (upstream {meta['upstream_small_model']}), "
      f"everything else on {meta['backbone']} (upstream {meta['upstream_backbone']})")
PY

# A WRITABLE skill library: a session may write access skills into searchos/skills/library/access at
# its end, and the clone is mounted read-only.
cp -a "$CLONE/searchos/skills/library" "$OUT/skills_library" || exit 5

# ------------------------------------------------------------------ mounts, innermost last
# (docker orders binds by destination depth, so the deeper ones win)
#   clone ro                     code (and the environment, when it lives inside the clone)
#   empty dir over datasets      gold CSVs, annotator traces, the answer-bearing jsonl
#   empty dir over .git          the same gold, committed
#   empty dir over eval_results  outputs of earlier runs kept in the clone
#   empty file over .env         the endpoint URL and key a clone may keep in plain text
#   inputs ro                    sanitised questions, empty gold stubs, the role map
#   skills_library rw            the skill library's write target
#   interpreter ro               the Python installation the environment's bin/python links to
#   recipe ro                    run.sh and searchos_sf_profiles.py
#   <run dir> rw                 outputs, page cache
PYHOME=$(dirname "$(dirname "$(readlink -f "$AGENT_VENV/bin/python")")")
M="$CLONE:$CLONE:ro $OUT/inputs/empty_datasets:$CLONE/datasets:ro"
[ -e "$CLONE/.git" ] && M="$M $OUT/inputs/empty_git:$CLONE/.git:ro"
[ -e "$CLONE/eval_results" ] && M="$M $OUT/inputs/empty_results:$CLONE/eval_results:ro"
[ -e "$CLONE/.env" ] && M="$M $OUT/inputs/empty.env:$CLONE/.env:ro"
M="$M $OUT/inputs:$OUT/inputs:ro $OUT/skills_library:$CLONE/searchos/skills/library $PYHOME:$PYHOME:ro $HERE:$HERE:ro"
case "$AGENT_VENV/" in "$CLONE"/*) ;; *) M="$M $AGENT_VENV:$AGENT_VENV:ro";; esac
M="$M $OUT:$OUT"
echo "$M" | tr ' ' '\n' > "$OUT/mounts.txt"

# ------------------------------------------------------------------ settings for run.sh
# Locations, model names and the optional switches the caller set. No key is written here.
{
  printf 'export AGENT_DIR=%q AGENT_VENV=%q\n' "$AGENT_DIR" "$AGENT_VENV"
  printf 'export BACKBONE_MODEL=%q SMALL_MODEL=%q\n' "$BACKBONE_MODEL" "$SMALL_MODEL"
  printf 'export SEARCHOS_BACKBONE=%q SEARCHOS_SMALL_BACKBONE=%q SEARCHOS_REASONING_EFFORT=%q\n' "$BACKBONE" "$SMALL_BACKBONE" "$EFFORT"
  for v in SEARCHOS_SEARCH_PROVIDER SEARCHOS_JINA_KEY SEARCHOS_METER_HOSTS DOCKER_BRIDGE_IP; do
    [ -z "${!v+x}" ] || printf 'export %s=%q\n' "$v" "${!v}"
  done
} > "$OUT/inputs/env.sh"
echo "[prepare] $OUT/mounts.txt ($(wc -l < "$OUT/mounts.txt") mounts), $OUT/inputs/env.sh" >&2
