#!/usr/bin/env bash
# AgentSPEX: host-side preparation of an ELAIPBench run, before the metered environment starts.
#
#     prepare.sh --benchmark elaipbench --ids <ids.json> --out <run folder>
#
# Called by `python -m compare sota run agentspex elaipbench` (recipe.yaml: entry.prepare). Needs
# AGENT_DIR (the patched clone), AGENT_VENV (its Python environment) and the variables of
# compare/env.sh; the runner sets them. Makes no model call.
#
# Upstream's runner (src/benchmarks/elaipbench/run.py) reads the questions with
#     datasets.load_dataset("KangKang625/ELAIPBench", data_files="elabench.jsonl", split="train")
# and has no option for a local file. The run itself sits behind an egress proxy that admits only
# the model endpoint, so the dataset is fetched here, on the host, into a cache of its own:
#     AGENTSPEX_HF_HOME   default $COMPARE_WORK/datasets/agentspex_hf   (HF_HOME of both scripts)
# The same call, with the agent's own interpreter, fills the cache when it is empty. Then the call is
# made a second time in offline mode (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1), which is how run.sh
# starts the runner, and must return the 403 questions; otherwise this script refuses and nothing
# is run. A cache that already answers offline is used as it is, without a network request.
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
[ "$BENCH" = elaipbench ] && [ -n "$IDS" ] && [ -n "$OUT" ] \
  || { echo "usage: prepare.sh --benchmark elaipbench --ids <ids.json> --out <run folder>" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
. "$HERE/../../compare/env.sh"
: "${AGENT_VENV:?AGENT_VENV (the Python environment of the agent) is not set}"
PY="$AGENT_VENV/bin/python"
test -x "$PY" || { echo "refusing: $PY is missing (python -m compare sota setup agentspex)"; exit 5; }

CACHE=${AGENTSPEX_HF_HOME:-$COMPARE_WORK/datasets/agentspex_hf}
mkdir -p "$CACHE" || exit 5
# Only HF_HOME decides where the cache is, here and in run.sh.
unset HF_DATASETS_CACHE HF_HUB_CACHE HUGGINGFACE_HUB_CACHE

LOAD='import sys
from datasets import load_dataset
ds = load_dataset("KangKang625/ELAIPBench", data_files="elabench.jsonl", split="train")
if len(ds) != 403:
    sys.exit(f"expected 403 ELAIPBench questions, the dataset has {len(ds)}")
print(f"{len(ds)} questions")'

offline() { HF_HOME="$CACHE" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PY" -c "$LOAD"; }

if offline >/dev/null 2>&1; then
  echo "[prepare] the dataset cache at $CACHE answers offline; no download"
else
  echo "[prepare] filling the dataset cache at $CACHE from the Hugging Face Hub (host network, before the run)"
  HF_HOME="$CACHE" HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" -c "$LOAD" \
    || { echo "refusing: KangKang625/ELAIPBench could not be loaded into $CACHE"; exit 5; }
fi
n=$(offline 2>/dev/null) || { echo "refusing: the cache at $CACHE does not load in offline mode; the run cannot read its questions"; exit 5; }
echo "[prepare] offline load: $n; run.sh reads the dataset from $CACHE with HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1"
exit 0
