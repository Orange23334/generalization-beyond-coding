#!/usr/bin/env bash
# EnSI-RAG on OOLONG, strict query-wise. Runs INSIDE the sidecar; run.sh copies this file into the
# run folder and starts it. One query at a time, upstream's three commands, one work dir.
#
#     run_strict.sh <ensi-rag-oolong-eval dir> <slice> <ids,comma> <work dir> <python> <backbone model> <small model> [<dry: 0|1>]
#
# $PROBE_DIR (the run folder), $OPENAI_BASE_URL and $OPENAI_API_KEY come from the sandbox wrapper.
E=$1; SLICE=$2; IDS=$3; WORK=$4; PY=$5; BACKBONE=$6; SMALL=$7
DRY=${8:-0}
set -u
export USER=agent LOGNAME=agent PYTHONUNBUFFERED=1
export TMPDIR="$PROBE_DIR/tmp" PYTHONPYCACHEPREFIX="$PROBE_DIR/pycache"
WORK=${WORK:-$PROBE_DIR/work}
mkdir -p "$TMPDIR" "$PYTHONPYCACHEPREFIX" "$WORK"
# The dataset-stream branch of step 0 must be impossible to take by accident. It is not taken:
# dataset.local_jsonl is set in the config and asserted twice below. If anything ever did take it,
# these make it fail at once and by name instead of retrying into an egress proxy that answers 403.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$PROBE_DIR/hf" HF_DATASETS_CACHE="$PROBE_DIR/hf/datasets"
mkdir -p "$HF_HOME"
test -n "${OPENAI_API_KEY:-}" || { echo "refusing: OPENAI_API_KEY is empty inside the container"; exit 3; }
test -n "${OPENAI_BASE_URL:-}" || { echo "refusing: OPENAI_BASE_URL is unset inside the container"; exit 3; }
test -r "$SLICE" || { echo "refusing: the offline slice is not readable inside the container: $SLICE"; exit 3; }
test -w "$WORK" || { echo "refusing: the work dir is not writable inside the container: $WORK"; exit 3; }
CFG="$PROBE_DIR/config.yaml"
test -f "$CFG" || { echo "refusing: $CFG is missing"; exit 3; }
grep -q "^  local_jsonl: $SLICE\$" "$CFG" || { echo "refusing: local_jsonl does not name the offline slice"; exit 3; }
cd "$E" || exit 3
FIRST=${IDS%%,*}
# No cost, no network: ask upstream's own loader what it resolved, and refuse if it is not the
# offline slice at the operating point of the comparison (`--dry-run` validates and prints the
# resolved configuration without downloads or API calls).
"$PY" 03_run_oolong_qa.py --config "$CFG" --start "$FIRST" --limit 1 --dry-run \
  > "$PROBE_DIR/resolved_config.txt" 2>&1 \
  || { echo "refusing: upstream's --dry-run resolve failed"; tail -25 "$PROBE_DIR/resolved_config.txt"; exit 3; }
"$PY" "$PROBE_DIR/inputs/assert_resolved.py" \
  "$PROBE_DIR/resolved_config.txt" "$SLICE" "$OPENAI_BASE_URL" "$WORK" "$FIRST" "$BACKBONE" "$SMALL" || exit 3
echo "[container] HF_HUB_OFFLINE=$HF_HUB_OFFLINE HF_DATASETS_OFFLINE=$HF_DATASETS_OFFLINE (the stream branch is dead)"
[ "$DRY" = 1 ] && echo "[container] DRY RUN: 03_run_oolong_qa.py will be SKIPPED; no model call is made"
rc=0
for q in ${IDS//,/ }; do
  t0=$(date +%s)
  if "$PY" 00_download_oolong_synth.py --config "$CFG" --start "$q" --limit 1 \
     && "$PY" "$PROBE_DIR/inputs/selcheck.py" "$WORK/selected_queries.jsonl" "$q" \
            "$PROBE_DIR/inputs/expected_selection.json" "$PROBE_DIR/selection_check.jsonl" \
     && "$PY" 01_build_oolong_passages.py --config "$CFG" --start "$q" --limit 1 \
     && { if [ "$DRY" = 1 ]; then echo "[dry] 03_run_oolong_qa.py skipped for query $q (no paid call)";
          else "$PY" 03_run_oolong_qa.py --config "$CFG" --start "$q" --limit 1; fi; }
  then qrc=0; else qrc=$?; fi
  el=$(( $(date +%s) - t0 ))
  printf '{"query": %s, "elapsed_s": %s, "rc": %s, "dry": %s}\n' "$q" "$el" "$qrc" "$DRY" >> "$PROBE_DIR/timing.jsonl"
  echo "query $q done in ${el}s (rc=$qrc)"
  if [ "$qrc" -ne 0 ]; then rc=$qrc; break; fi
done
echo "[container] predictions on disk: $(ls "$WORK/predictions" 2>/dev/null | wc -l) in $WORK/predictions"
exit $rc
