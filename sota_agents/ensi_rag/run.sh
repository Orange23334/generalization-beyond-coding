#!/usr/bin/env bash
# EnSI-RAG: the agent-specific part of one OOLONG run, STRICT QUERY-WISE.
#
#     run.sh --benchmark oolong --ids <ids.json> --out <run folder>
#
# Started by `python -m compare sota run ensi_rag oolong --ids ...` on the host side of the metered
# and proxied environment (compare/metering/probe.sh), which provides OPENAI_BASE_URL (the usage
# meter), OPENAI_API_KEY, HTTPS_PROXY, HTTP_PROXY, NO_PROXY, PROBE_DIR, AGENT_DIR (the clone, no
# patch), AGENT_VENV (its Python environment) and the variables of compare/env.sh.
#
# What runs: upstream's own three commands per query (00_download_oolong_synth.py,
# 01_build_oolong_passages.py, 03_run_oolong_qa.py), each with `--start <i> --limit 1`,
# sequentially, into ONE work dir, inside Harbor's egress-control sidecar (sandbox: sidecar;
# run.sh enters it itself). 03_run_oolong_qa.py is upstream's strict query-wise path: it extracts
# the records of the whole context window again for every query, so one query's artifacts cannot
# reach another, and it is the only producer upstream's own scorer accepts. Upstream's CLI selects
# a contiguous slice only, which is why a sample is run one query at a time; its resume skips a
# query that already has a strict prediction in the work dir.
#
# Data: upstream's step 0 has two input branches, the dataset stream from the Hub and
# `dataset.local_jsonl`. The benchmark's network policy admits the model endpoint only, so the run
# uses the offline branch over a slice file built beforehand (prepare_slice.sh). The repository
# tree and the benchmark folder are not mounted. Each dataset row carries its own `answer` field;
# the answer prompt does not include it (question, task metadata, extracted records, output
# format), and it ends up only in the prediction record as `gold_answer`.
#
# Mounts: the evaluation package of the clone (ro), the Python environment (ro), the CPython
# install it links to (ro), the slice file (ro), the run folder (rw), and ENSI_WORKDIR when a work
# dir is shared between runs (rw).
set -u
unset METER_STRIP_KEYS

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"

SLUG=""; IDS_FILE=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --benchmark) SLUG=$2; shift 2;;
    --ids)       IDS_FILE=$2; shift 2;;
    --out)       OUT=$2; shift 2;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2;;
  esac
done
[ "$SLUG" = oolong ] && [ -n "$IDS_FILE" ] && [ -n "$OUT" ] || { echo "usage: run.sh --benchmark oolong --ids <ids.json> --out <run folder>" >&2; exit 2; }
: "${AGENT_DIR:?AGENT_DIR (the clone) is not set}"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
: "${OPENAI_BASE_URL:?OPENAI_BASE_URL is not set: run.sh must be started inside the metered environment}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
: "${HTTPS_PROXY:?HTTPS_PROXY is not set}"
[ "${HARBOR_SANDBOX:-0}" != 1 ] || { echo "refusing: run.sh enters the sidecar itself; start it on the host side of the metered environment"; exit 5; }

E=$AGENT_DIR/ensi-rag-oolong-eval
PY="$AGENT_VENV/bin/python"
SANDBOX="${COMPARE_SANDBOX:-$COMPARE_REPO/compare/metering/harbor_sandbox.sh}"
SLICE=${ENSI_SLICE:-$COMPARE_WORK/datasets/oolong/ensi_slice/selected_queries.jsonl}
# sha256 of the reference slice. A slice rebuilt later can differ in bytes; set
# ENSI_SLICE_SHA256 to its hash, or to the empty string to rely on the per-id comparison with the
# benchmark's instances alone.
SLICE_SHA=${ENSI_SLICE_SHA256-b05ca3200aaca99497e5f6d79b8bce150ef644ea50e28648919ee10aa9c27f52}
INSTANCES=$COMPARE_WORK/instances/oolong/_cmp/variables   # written by compare/harness/materialize.py
DRY=${ENSI_DRY:-0}
for p in "$PY" "$IDS_FILE" "$SANDBOX" "$INSTANCES" "$E/configs/oolong_openai.yaml" \
         "$E/00_download_oolong_synth.py" "$E/01_build_oolong_passages.py" "$E/03_run_oolong_qa.py"; do
  test -e "$p" || { echo "refusing: missing $p"; exit 5; }
done
test -f "$SLICE" || { echo "refusing: the offline OOLONG slice $SLICE is missing (build it with prepare_slice.sh)"; exit 6; }

# STRICT QUERY-WISE: the command invoked is upstream's strict entry point, in this clone.
# 03_run_oolong_qa.py dispatches to qa_main, which stamps every prediction strict_querywise and is
# the only producer upstream's scorer accepts; the stagewise path is a different file and is never
# called here. Checked, not assumed.
grep -q '^from ensi_oolong.cli import qa_main$' "$E/03_run_oolong_qa.py" \
  || { echo "refusing: $E/03_run_oolong_qa.py no longer dispatches to qa_main (strict query-wise)"; exit 5; }
grep -q 'prediction\["qa_execution_mode"\] = "strict_querywise"' "$E/ensi_oolong/steps.py" \
  || { echo "refusing: steps.py no longer stamps predictions strict_querywise"; exit 5; }
grep -q 'if row.get("qa_execution_mode") != "strict_querywise"' "$E/ensi_oolong/steps.py" \
  || { echo "refusing: the scorer in steps.py no longer refuses non-strict predictions"; exit 5; }
# ...and the offline input branch relied on is still upstream's own, at this commit.
grep -q 'if dataset.get("local_jsonl"):' "$E/ensi_oolong/steps.py" \
  || { echo "refusing: steps.py no longer has the local_jsonl branch"; exit 5; }

IDS=$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(",".join(str(int(i)) for i in (s["ids"] if isinstance(s, dict) else s)))' "$IDS_FILE") \
  && [ -n "$IDS" ] || { echo "refusing: no instance ids in $IDS_FILE"; exit 6; }

mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
test ! -e "$OUT/inputs" || { echo "refusing: $OUT/inputs exists (use a new --out; share ENSI_WORKDIR to reuse finished queries)"; exit 3; }
case "$OUT$SLICE" in *'#'*|*' '*) echo "refusing: paths must not contain '#' or a space"; exit 5;; esac

# A shared work dir, so that a later run pays only for the queries it adds (optional). Upstream's
# resume keys on work_dir/predictions/query_NNNNNN.json plus a signature over the two models and
# the retrieval strategy. Never point it at a work dir filled by another execution mode or outside
# the sidecar. The path is canonicalised: it is what is mounted and what the config records.
WORK=${ENSI_WORKDIR:-}
SHARED=()
if [ -n "$WORK" ]; then
  WORK=$(readlink -m "$WORK") || { echo "refusing: cannot canonicalise ENSI_WORKDIR"; exit 5; }
  case "$WORK" in *'#'*|*' '*) echo "refusing: ENSI_WORKDIR must not contain '#' or a space"; exit 5;; esac
  mkdir -p "$WORK" || { echo "refusing: cannot create $WORK"; exit 5; }
  SHARED=(--mount "$WORK:$WORK")
  echo "[workdir] shared: $WORK (upstream's resume skips queries already answered here)"
else
  WORK=$OUT/work
fi

# The offline dataset input: structurally what `--start i` expects, and equal to the benchmark's
# instances on every id of this run. Writes $OUT/inputs/{source_split_index,expected_selection}.json.
python3 "$HERE/check_slice.py" "$SLICE" "$SLICE_SHA" "$IDS_FILE" "$OUT" "$INSTANCES" || exit 6
cp "$IDS_FILE" "$OUT/ids.json"
cp "$HERE/assert_resolved.py" "$HERE/selcheck.py" "$HERE/run_strict.sh" "$OUT/inputs/" || exit 5

to_bridge() { printf '%s' "${1/127.0.0.1/$DOCKER_BRIDGE_IP}" | sed "s#//localhost#//$DOCKER_BRIDGE_IP#"; }
hostport() { printf '%s' "$1" | sed -E 's#^[a-z]+://##; s#/.*$##'; }
S_BASE=$(to_bridge "$OPENAI_BASE_URL"); S_PROXY=$(to_bridge "$HTTPS_PROXY")

# The configuration: upstream's example file with the values of this run (make_config.py lists
# them). The endpoint is the meter as the container reaches it; upstream lets the environment
# variable OPENAI_BASE_URL override the file, so both carry the same address.
"$PY" "$HERE/make_config.py" --upstream "$E/configs/oolong_openai.yaml" --out "$OUT/config.yaml" \
      --base-url "$S_BASE" --work-dir "$WORK" --output-root "$OUT" \
      --backbone "$BACKBONE_MODEL" --small "$SMALL_MODEL" --local-jsonl "$SLICE" --start 0 --limit 1 \
  || { echo "refusing: the configuration was not written"; exit 5; }

[ "$DRY" = 1 ] && echo "[launch] ======== DRY RUN (ENSI_DRY=1): no model call ========"
BASEPY=$("$PY" -c 'import sys; print(sys.base_prefix)') || exit 5
MOUNTS=(--mount "$E:$E:ro" --mount "$BASEPY:$BASEPY:ro" --mount "$SLICE:$SLICE:ro" --mount "$OUT:$OUT")
case "$AGENT_VENV/" in "$E"/*) ;; *) MOUNTS+=(--mount "$AGENT_VENV:$AGENT_VENV:ro");; esac
OPENAI_BASE_URL="$S_BASE" HTTPS_PROXY="$S_PROXY" HTTP_PROXY="$S_PROXY" \
NO_PROXY="localhost,127.0.0.1,$DOCKER_BRIDGE_IP" PROBE_DIR="$OUT" HARBOR_SANDBOX=1 \
bash "$SANDBOX" --allow "$(hostport "$S_BASE"),$(hostport "$S_PROXY")" --name "oolong_$(basename "$OUT")" \
     "${MOUNTS[@]}" ${SHARED[@]+"${SHARED[@]}"} \
     -- bash "$OUT/inputs/run_strict.sh" "$E" "$SLICE" "$IDS" "$WORK" "$PY" "$BACKBONE_MODEL" "$SMALL_MODEL" "$DRY"
rc=$?
echo "agent command exit $rc; predictions: $WORK/predictions; per-query timing: $OUT/timing.jsonl"
exit $rc
