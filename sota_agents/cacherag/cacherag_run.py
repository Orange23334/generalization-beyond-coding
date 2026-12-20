#!/usr/bin/env python3
"""Run CacheRAG (upstream driver plus the patches of this recipe) on the 578 knowledge-graph questions
of CRAG, writing per-item answers in the shape of the files upstream released.

    cacherag_run.py --out DIR [--splits head,torso,tail] [--limit N] [--model MODEL]

What runs: `scripts/crag-cacherag-deepseek-exp.py`, upstream's own experiment driver, from the
`scripts/` directory it expects (every path in it is relative to that). The role upstream gives to
`deepseek-chat` (planning, chained tool selection, answering) goes to CRAG_LLM_MODEL on
OPENAI_BASE_URL. The Llama-3.1-8B-Instruct router stays a local Hugging Face pipeline on the GPU,
loaded from CRAG_ROUTER_MODEL_DIR (default: the snapshot of `unsloth/Llama-3.1-8B-Instruct`, an
ungated mirror of the same weights, in the Hugging Face cache). The CRAG mock API must be serving
on CRAG_SERVER (default http://127.0.0.1:8000); its `cragkg/` data is also read directly from
`mockapi/crag-mock-api/` in the clone.

The driver processes the items of a split in file order and writes every successful plan back
into its in-memory plan cache, so the answers depend on the order and a split must run from its
first item without interruption.

Output: `DIR/full-backup-{head,torso,tail}-test-2.jsonl` (the "-2" is upstream's lambda index), one
record per item: interaction_id, question, ground_truth, domain, query_time, answer, duration.
`DIR/run.log` is the driver's console, `DIR/run_env.json` the switches of the run.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))                       # the repository root, for `compare`
from compare.paths import AGENTS, BACKBONE_MODEL, RUNS, SERVICES   # noqa: E402

CLONE = Path(os.environ.get("AGENT_DIR", str(AGENTS / "cacherag")))
VENV = Path(os.environ.get("AGENT_VENV", str(CLONE / ".venv"))) / "bin" / "python"
HF_CACHE = os.environ.get("HF_HOME", str(SERVICES / "hf_cache"))
ROUTER = os.environ.get("CRAG_ROUTER_MODEL_DIR") or next(iter(glob.glob(
    HF_CACHE + "/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/*")), "unsloth/Llama-3.1-8B-Instruct")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--splits", default="head,torso,tail")
    ap.add_argument("--limit", type=int, default=0, help=">0: first N items of each split (smoke)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: $COMPARE_WORK/runs/cacherag/<run>)")
    ap.add_argument("--model", default=os.environ.get("CRAG_LLM_MODEL", BACKBONE_MODEL))
    a = ap.parse_args()
    if not (os.environ.get("OPENAI_BASE_URL") and os.environ.get("OPENAI_API_KEY")):
        sys.exit("OPENAI_BASE_URL and OPENAI_API_KEY must be set")
    out = (a.out if a.out is not None else RUNS / "cacherag" / a.run).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "CRAG_LLM_MODEL": a.model,
        "CRAG_OMIT_TEMPERATURE": env.get("CRAG_OMIT_TEMPERATURE", "1"),
        "CRAG_ROUTER_MODEL_DIR": ROUTER,
        "CRAG_LIMIT": str(a.limit),
        "CRAG_SPLITS": a.splits,
        "CRAG_OUTPUT_DIR": str(out) + "/",
        "CRAG_SERVER": env.get("CRAG_SERVER", "http://127.0.0.1:8000"),
        "HF_HOME": env.get("HF_HOME", HF_CACHE),
        "NO_PROXY": env.get("NO_PROXY", "localhost,127.0.0.1"),
        "PYTHONUNBUFFERED": "1",
    })
    (out / "run_env.json").write_text(json.dumps({k: env[k] for k in sorted(env) if k.startswith("CRAG_")}
                                                 | {"model": a.model, "router": ROUTER}, indent=1))
    log = out / "run.log"
    print(f"run {a.run}: splits={a.splits} limit={a.limit or 'all'} model={a.model} router={ROUTER}")
    t0 = time.time()
    with log.open("a") as fh:
        rc = subprocess.call([str(VENV), "crag-cacherag-deepseek-exp.py"], cwd=str(CLONE / "scripts"),
                             env=env, stdout=fh, stderr=subprocess.STDOUT)
    n = sum(1 for f in out.glob("full-backup-*.jsonl") for _ in open(f))
    print(f"exit {rc} in {time.time() - t0:.0f}s; {n} record(s) in {out}; log {log}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
