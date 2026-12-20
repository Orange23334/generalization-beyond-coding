#!/usr/bin/env python3
"""GSEM on MedAgentsBench: retrieval from the shipped memory (static mode), one answering call per question.

    gsem_run.py --output-dir DIR [--only 0,1,2 | --n N] [--resume]

GSEM releases no MedAgentsBench evaluation code. What it does release is the memory (1,465
experiences, entity graph, experience graph, lexicon) and two agents: the experience-injected
ReasoningAgent (src/phase3/ttl/reasoning_agent.py) and a multiple-choice ReAct agent
(src/phase1/agents/react_agent_mcqa.py). This runner builds the multiple-choice path from those
parts: GSEM's own graph retrieval (GSEMAgent = FindStartTwoStage + multi-start traversal, the final
method of the GSEM paper) over the question and its options, GSEM's own experience-injection system
prompt, and GSEM's own multiple-choice user prompt ("Final Answer: <option letter>"), one chat
completion.

Mode. `--mode static` (the only mode implemented): the shipped memory is read-only. GSEM's
test-time-learning pipeline (src/phase3/ttl/online_pipeline.py) judges its own answer against the
gold label after every case and updates the memory from that feedback. Running it on the
evaluation set gives the agent the test labels as it goes, which the coding agent never sees, so it
is not what this runner does.

Endpoint: OPENAI_BASE_URL / OPENAI_API_KEY (exported under the DEEPSEEK_* names GSEM reads), model
GSEM_MODEL (default: the backbone model); embeddings EMBEDDING_* (default: an OpenAI-compatible
embedding endpoint serving nvidia/NV-Embed-v2 on 127.0.0.1:8900; the cache under
src/phase3/retrieval/data/ must have been rebuilt with the same model, see NOTES.md);
GSEM_OMIT_TEMPERATURE=1 and GSEM_TRAVERSAL_MAX_TOKENS (patch 0001; default 4096 here, upstream 256).
Instances come from GSEM_ADAPTER_DIR when it holds a dataset_adapter.py (the gold-free view that
prepare.sh stages for the sandbox), else from the benchmark folder.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))                       # the repository root, for `compare`
from compare.paths import AGENTS, BACKBONE_MODEL, benchmark_dir    # noqa: E402
sys.path.remove(str(HERE.parents[2]))                          # GSEM's own top-level modules come first

SPEC = benchmark_dir("medagentsbench")
BUILD = Path(os.environ.get("GSEM_ADAPTER_DIR") or SPEC)       # the staged gold-free view, if any
GSEM = Path(os.environ.get("GSEM_DIR") or os.environ.get("AGENT_DIR") or str(AGENTS / "gsem"))
MODEL = os.environ.get("GSEM_MODEL", BACKBONE_MODEL)
LETTER = re.compile(r"Final Answer\s*:\s*\**\s*(?:The answer is\s*|Option\s*|Choose\s*)?\(?([A-J])\)?\b", re.I)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--only", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mode", choices=["static"], default="static")
    ap.add_argument("--top-k", type=int, default=5, help="FindStartTwoStage start nodes (upstream default 5)")
    a = ap.parse_args()

    base = os.environ.get("OPENAI_BASE_URL"); key = os.environ.get("OPENAI_API_KEY")
    if not base or not key:
        print("OPENAI_BASE_URL / OPENAI_API_KEY required", file=sys.stderr); return 2
    os.environ.update({
        "DEEPSEEK_API_KEY": key, "DEEPSEEK_BASE_URL": base, "DEEPSEEK_MODEL_NAME": MODEL,
        "EMBEDDING_API_KEY": os.environ.get("EMBEDDING_API_KEY", "dummy"),
        "EMBEDDING_BASE_URL": os.environ.get("EMBEDDING_BASE_URL", "http://127.0.0.1:8900/v1"),
        "EMBEDDING_MODEL": os.environ.get("EMBEDDING_MODEL", "nvidia/NV-Embed-v2"),
        "GSEM_OMIT_TEMPERATURE": "1",
        "GSEM_TRAVERSAL_MAX_TOKENS": os.environ.get("GSEM_TRAVERSAL_MAX_TOKENS", "4096"),
    })
    os.chdir(GSEM)                                   # GSEM resolves its data paths relative to the repo
    sys.path.insert(0, str(GSEM)); sys.path.insert(0, str(GSEM / "src" / "phase3" / "retrieval"))
    sys.path.insert(0, str(GSEM / "evaluation" / "baselines"))
    from gsem_agent import GSEMAgent                          # noqa: E402
    import agent as _traversal_agent                          # noqa: E402  (src/phase3/retrieval/agent.py)
    from src.phase1.prompts import REACT_WITH_EXPERIENCES_SYSTEM_PROMPT, ERV_EXPERIENCES_SECTION  # noqa: E402
    from langchain_openai import ChatOpenAI                   # noqa: E402
    from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

    calls = {"traversal": 0}
    _orig = _traversal_agent.call_llm
    def counted(messages):
        calls["traversal"] += 1
        return _orig(messages)
    _traversal_agent.call_llm = counted
    for modname in ("retriver", "retriver_multi_start"):
        if modname in sys.modules:
            setattr(sys.modules[modname], "call_llm", counted)

    adapter_dir = BUILD if (BUILD / "dataset_adapter.py").is_file() else SPEC
    Ad = _load(adapter_dir / "dataset_adapter.py", "medagentsbench_adapter")
    idx = [int(x) for x in a.only.split(",")] if a.only else list(range(a.n or Ad.n_instances()))

    retriever = GSEMAgent(top_k=a.top_k)
    # No temperature: the backbone rejects it. Reasoning effort is sent explicitly:
    # GSEM_REASONING_EFFORT, unset OR explicitly empty -> medium, always sent (patches 0005 and 0006
    # do the same at the two call sites inside the clone).
    _effort = os.environ.get("GSEM_REASONING_EFFORT", "medium").strip() or "medium"
    llm = ChatOpenAI(model=MODEL, openai_api_key=key, openai_api_base=base, reasoning_effort=_effort)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for i in idx:
        d = a.output_dir / str(i); d.mkdir(exist_ok=True); rp = d / "record.json"
        if a.resume and rp.exists():
            recs.append(json.loads(rp.read_text())); print(f"  [{i}] resume", flush=True); continue
        inst = Ad.load_instance(i); ir = inst["instance_result"]
        question = str(inst.get("question") or ""); options = inst.get("options") or ir.get("options") or {}
        if isinstance(options, list):
            options = {chr(65 + k): v for k, v in enumerate(options)}
        options_text = "\n".join(f"{k}: {v}" for k, v in sorted(options.items()))
        rec = {"instance": i, "dataset": ir.get("dataset"), "realidx": ir.get("realidx"), "model": MODEL,
               "mode": a.mode, "top_k": a.top_k, "n_options": len(options)}
        t0 = time.time(); calls["traversal"] = 0
        try:
            experiences = retriever.retrieve(f"{question}\n\nOptions:\n{options_text}", task_type="diagnosis")
            rec["retrieved_ids"] = [e.get("id") or e.get("exp_id") for e in experiences]
            rec["query_entities"] = list(getattr(retriever, "last_query_entities", []) or [])
            exp_text = "\n".join(
                f"Experience {k} [{e.get('type', 'Unknown')}]:\nTask: {e.get('task_type', '')}\n"
                f"Condition: {e.get('condition', '')}\nGuidance: {e.get('content', '')}\n"
                for k, e in enumerate(experiences, 1))
            section = ERV_EXPERIENCES_SECTION.format(experiences_text=exp_text) if exp_text else ""
            system = REACT_WITH_EXPERIENCES_SYSTEM_PROMPT.format(experiences_section=section)
            human = f"Question:\n{question}\n\nOptions:\n{options_text}\n\nPlease use ReAct reasoning."
            resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
            text = resp.content if isinstance(resp.content, str) else "".join(
                p.get("text", "") for p in resp.content if isinstance(p, dict))
            m = LETTER.search(text)
            rec.update(raw_answer=text, final_answer=(m.group(1).upper() if m else None),
                       answer_source=("final_answer_line" if m else "unparsed"),
                       usage=getattr(resp, "usage_metadata", None) or getattr(resp, "response_metadata", {}).get("token_usage"),
                       success=bool(m))
        except Exception as e:                       # noqa: BLE001
            rec.update(success=False, final_answer=None, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
        rec["traversal_llm_calls"] = calls["traversal"]; rec["elapsed_s"] = round(time.time() - t0, 1)
        rp.write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str))
        recs.append(rec)
        print(f"  [{i}] {rec.get('dataset')} answer={rec.get('final_answer')} gold={ir.get('answer_idx')} "
              f"retrieved={len(rec.get('retrieved_ids') or [])} traversal_calls={rec['traversal_llm_calls']} {rec['elapsed_s']}s"
              + (f"  ERR: {rec['error'][:100]}" if rec.get("error") else ""), flush=True)
    assert len(recs) == len(idx)
    ok = sum(1 for r in recs if r.get("success"))
    # `success` is False for TWO different things: a record that raised, and a record whose model
    # declined to name an option letter (for example "None of the options is correct"). The exit
    # status reports only the first: zero when every requested id produced a record, non-zero only
    # when one actually errored. The parse rate is an answer-quality metric; it is written to
    # _summary.json and stdout, and the scorer counts it as n_unparsed.
    errored = sum(1 for r in recs if r.get("error"))
    (a.output_dir / "_summary.json").write_text(json.dumps(
        {"n": len(recs), "parsed": ok, "unparsed": len(recs) - ok - errored, "errored": errored,
         "model": MODEL, "mode": a.mode}, indent=2))
    print(json.dumps({"n": len(recs), "parsed": ok, "unparsed": len(recs) - ok - errored, "errored": errored}))
    return 0 if errored == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
