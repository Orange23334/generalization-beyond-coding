#!/usr/bin/env python3
"""Earth-Agent on the shared backbone: the paper's Auto-Planning run, per question.

Adapted from Earth-Agent (https://github.com/opendatalab/Earth-Agent, commit
ca1dfaef750654331308a434966d307f1728fd90, MIT License, Copyright (c) 2026 OpenDataLab): the system
prompt is copied from scripts/langchain_gpt5_autoplan.py and the query construction re-implements
that script's load_questions logic. Modified: see NOTES.md.

A faithful re-run of scripts/langchain_gpt5_autoplan.py -- same system prompt, same query string
(AP question + data dir + lettered choices, built by the repository's own load_questions logic),
same MCP tool servers (Analysis, Index, Inversion, Perception, Statistics under agent/tools/),
same LangGraph create_react_agent, same recursion_limit 50 / max_execution_time 300 -- over the
benchmark's 247 instances (the scorer's key set; question43 is unscorable and not emitted), one
question at a time as upstream does. Differences, all recorded per record:
  * backbone: `temperature=0.1` is dropped and the calls go through /v1/responses
    (earthagent_backbone_shim.py);
  * reasoning effort is sent explicitly: EARTHAGENT_REASONING_EFFORT, default "medium" when the
    variable is unset or empty. On the Responses path it goes as `reasoning={"effort": ...}`
    (langchain-openai 0.3.32 `reasoning`);
  * clean environment per question: upstream points every tool server at ONE scratch dir for the
    whole run; here each question gets a fresh, empty tool_tmp and its own MultiServerMCPClient
    pointed at it, and the dir is removed once the record is written (its file count and size are
    kept in the record; EARTHAGENT_KEEP_TOOL_TMP=1 keeps it).
The query builder is byte-identical to upstream: over the release's own question.json (v1.0,
ae155ea) it reproduces all 223 non-error queries in evaluate_langchain/gpt5_AP/extracted_tool_calls
.json; at the pin (ca1dfae) 16 questions read differently because question.json was revised after
the release (f41b31c, 3aa6213), and the pin is what both agents are given.

    earthagent_run.py --output-dir DIR [--only 0,1,2 | --n N] [--resume] [--model M]

Run with the conda environment that carries GDAL, from the Earth-Agent clone (AGENT_DIR); the
rasters must be reachable as <clone>/benchmark/data/question{N}/. EARTHBENCH_ADAPTER_DIR names the
folder whose dataset_adapter.py maps an instance id to its question; prepare.sh points it at a copy
with a gold-stripped source cache. The record keeps the final assistant text verbatim;
earthbench_polish.py rewrites it into <Answer>X<Answer> and score.py hands that to the benchmark's
evaluator.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import earthagent_backbone_shim  # noqa: E402,F401  (must precede langchain_openai imports)

SPEC = HERE.parents[2] / "benchmarks" / "earthbench"
BUILD = Path(os.environ.get("EARTHBENCH_ADAPTER_DIR") or SPEC)
EA = Path(os.environ.get("EARTHAGENT_DIR") or os.environ["AGENT_DIR"])
EFFORT_ENV = "EARTHAGENT_REASONING_EFFORT"

# scripts/langchain_gpt5_autoplan.py:30-37 `sys_prompt`, verbatim.
SYS_PROMPT = '''
You are a geoscientist, and you need to use tools to answer multiple-choice questions about Earth observation data analysis. Note that if a tool returns an error, you can only try again once. Ultimately, you only need to explicitly tell me the correct choice.
ATTENTION:
1. When a tool returns "Result saved at /path/to/file", you must use the full returned path "/path/to/file" in all subsequent tool calls.
2. For each question, you must provide the choice you think is most appropriate.Don't gibe me another format. Your final answer format must be:
<Answer>Your choice<Answer>
'''


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_questions(path: Path) -> dict[str, dict]:
    """The repository's load_questions(), keyed by question id, AP_INDEX logic copied."""
    out = {}
    for qid, info in json.loads(path.read_text(encoding="utf-8")).items():
        ap = 0 if info["evaluation"][0]["type"] == "autonomous planning" else 1
        data = info["evaluation"][ap].get("data")
        data = info["evaluation"][1 - ap].get("data") if data is None else data
        if data is None:
            continue
        out[qid] = {"auto": info["evaluation"][ap]["question"], "instruct": info["evaluation"][1 - ap]["question"],
                    "data": data, "choices": info.get("choices")}
    return out


def build_query(q: dict) -> str:
    query = q["auto"] + q["data"]                     # upstream: no separator
    if q["choices"]:
        query += "\n".join([""] + [f"{chr(ord('A') + i)}.{c}" for i, c in enumerate(q["choices"])])
    return f"{SYS_PROMPT}\n\nQuestion: {query}"


def reasoning_effort() -> str:
    """Unset OR explicitly empty -> "medium". The parameter is always sent.

    Returning None for an empty value would omit the field and let the run proceed at
    whatever the endpoint defaults to, with nothing saying so. An invalid value is still forwarded
    verbatim; the consecutive-failure abort below stops that after a few questions rather than
    after all of them.
    """
    return (os.environ.get(EFFORT_ENV) or "").strip() or "medium"


def make_llm(model: str, key: str, base: str):
    """Upstream load_langchain_config()'s ChatOpenAI(**llm_kwargs), plus the effort pin.

    `temperature` stays in the call as upstream wrote it; the shim drops it and sets
    use_responses_api, so the effort is passed as the Responses field `reasoning` (langchain-openai
    0.3.32 base.py:515; _construct_responses_api_payload sends it as-is). Upstream's
    `extra_body={}` (config_gpt5.json.example generate_args) adds nothing to the request.
    """
    from langchain_openai import ChatOpenAI
    kw = dict(model=model, api_key=key, base_url=base, temperature=0.1, request_timeout=120)
    eff = reasoning_effort()
    if eff:
        kw["reasoning"] = {"effort": eff}
    return ChatOpenAI(**kw), eff


def tool_servers(tool_tmp: Path) -> dict:
    """The five tool servers, from the repository's own config, pointed at `tool_tmp`.

    The query embeds data paths relative to the repository root (benchmark/data/questionN), so the
    servers run with the root as cwd and `agent/tools/<Server>.py`; PYTHONPATH=agent/tools satisfies
    their `from utils import ...`. Upstream substitutes its one run-wide `temp_dir_path / 'out'` for
    the config's `tmp/tmp/out`; here that argument is the question's own scratch dir.
    """
    cfg = json.loads((EA / "agent" / "config_gpt5.json.example").read_text())
    env = {**os.environ, "PYTHONPATH": str(EA / "agent" / "tools")}
    servers = {}
    for name, sc in cfg["mcpServers"].items():
        args = [str(tool_tmp) if "tmp/tmp/out" in x else (f"agent/{x}" if x.startswith("tools/") else x) for x in sc["args"]]
        servers[name] = {"command": sys.executable if sc["command"] == "python" else sc["command"],
                         "args": args, "transport": "stdio", "cwd": str(EA), "env": env}
    return servers


def extract_answer(messages) -> str:
    """Upstream's extract_answer_from_response over the final AI message."""
    for m in reversed(messages):
        if getattr(m, "type", None) == "ai":
            c = m.content if isinstance(m.content, str) else "".join(
                b.get("text", "") for b in m.content if isinstance(b, dict))
            if "<Answer>" in c and "</Answer>" in c:
                return c[c.find("<Answer>") + len("<Answer>"):c.find("</Answer>")].strip()
            return c
    return "No answer found"


def serialise(messages) -> list[dict]:
    out = []
    for m in messages:
        d = {"type": getattr(m, "type", None)}
        c = m.content
        d["content"] = c if isinstance(c, str) else json.loads(json.dumps(c, default=str))
        tc = getattr(m, "tool_calls", None)
        if tc:
            d["tool_calls"] = [{"name": t.get("name"), "args": t.get("args")} for t in tc]
        if getattr(m, "name", None):
            d["name"] = m.name
        if d["type"] == "tool" and getattr(m, "status", None):
            d["status"] = m.status                        # "error" when ToolNode caught an exception
        out.append(d)
    return out


def _manifest(p: Path) -> dict:
    files = [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else []
    return {"files": len(files), "bytes": sum(f.stat().st_size for f in files)}


async def run(a) -> int:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.prebuilt import create_react_agent
    from langchain_core.messages import HumanMessage

    base = os.environ.get("OPENAI_BASE_URL"); key = os.environ.get("OPENAI_API_KEY")
    if not base or not key:
        print("OPENAI_BASE_URL / OPENAI_API_KEY required", file=sys.stderr); return 2
    os.chdir(EA)                                          # tools and data paths are repo-relative
    adapter_dir = BUILD if (BUILD / "dataset_adapter.py").is_file() else SPEC
    Ad = _load(adapter_dir / "dataset_adapter.py", "earthbench_adapter")
    questions = load_questions(EA / "benchmark" / "question.json")
    idx = [int(x) for x in a.only.split(",")] if a.only else list(range(a.n or Ad.n_instances()))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    keep_tmp = os.environ.get("EARTHAGENT_KEEP_TOOL_TMP", "") == "1"

    llm, effort = make_llm(a.model, key, base)
    print(f"model {a.model}; reasoning effort {effort!r} ({EFFORT_ENV}); fresh tool_tmp per question"
          f"{' (kept)' if keep_tmp else ' (removed after each record)'}", flush=True)
    tool_names = None

    recs = []
    for i in idx:
        d = a.output_dir / str(i); d.mkdir(exist_ok=True); rp = d / "record.json"
        if a.resume and rp.exists():
            recs.append(json.loads(rp.read_text())); print(f"  [{i}] resume", flush=True); continue
        inst = Ad.load_instance(i); ir = inst["instance_result"]
        qid = str(inst.get("question_number") or ir.get("question_number"))
        q = questions.get(qid)
        rec = {"instance": i, "question_id": qid, "subset": ir.get("subset"), "model": a.model,
               "regime": "AP", "recursion_limit": 50, "max_execution_time": 300, "reasoning_effort": effort}
        tool_tmp = d / "tool_tmp"
        rec["tool_tmp"] = str(tool_tmp)
        if tool_tmp.exists():                             # left by a crashed attempt at this question
            rec["tool_tmp_preexisting"] = _manifest(tool_tmp); shutil.rmtree(tool_tmp)
        tool_tmp.mkdir(parents=True)
        t_setup = time.time()
        if q is None:
            rec.update(success=False, error=f"question {qid} not in benchmark/question.json")
            t0 = time.time()
        else:
            rec["query"] = build_query(q)
            try:
                client = MultiServerMCPClient(tool_servers(tool_tmp))
                tools = await client.get_tools()
                names = sorted(t.name for t in tools)
                if tool_names is None:
                    tool_names = names
                    print(f"{len(tools)} tools from {len(client.connections)} MCP servers", flush=True)
                elif names != tool_names:
                    raise RuntimeError(f"tool set changed between questions: {sorted(set(names) ^ set(tool_names))[:10]}")
                agent = create_react_agent(llm, tools)
                rec["n_tools"] = len(tools); rec["tool_setup_s"] = round(time.time() - t_setup, 1)
                t0 = time.time(); rec["t_start"] = t0
                resp = await agent.ainvoke({"messages": [HumanMessage(content=rec["query"])]},
                                           config={"recursion_limit": 50, "max_execution_time": 300})
                msgs = resp.get("messages", [])
                rec.update(final_answer=extract_answer(msgs), n_messages=len(msgs),
                           n_tool_calls=sum(len(getattr(m, "tool_calls", None) or []) for m in msgs),
                           tools_used=sorted({t.get("name") for m in msgs for t in (getattr(m, "tool_calls", None) or [])}),
                           messages=serialise(msgs), success=True)
            except Exception as e:                     # noqa: BLE001
                t0 = rec.get("t_start", t_setup)
                rec.update(success=False, final_answer=None, error=f"{type(e).__name__}: {e}"[:600],
                           traceback=traceback.format_exc()[-2000:])
        rec["t_start"] = rec.get("t_start", t0); rec["t_end"] = time.time()
        rec["elapsed_s"] = round(rec["t_end"] - t0, 1)
        rec["tool_tmp_manifest"] = _manifest(tool_tmp)
        rp.write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str))
        if not keep_tmp:
            shutil.rmtree(tool_tmp, ignore_errors=True)
        recs.append(rec)
        print(f"  [{i}] {qid} {rec.get('subset')} tools={rec.get('n_tool_calls')} answer={str(rec.get('final_answer'))[:40]!r} "
              f"gold={ir.get('ground_truth')} {rec['elapsed_s']}s" + (f"  ERR: {rec['error'][:100]}" if rec.get("error") else ""), flush=True)
        # Stop on a run of consecutive failures. Every error here is caught per
        # question, so a systematic one (bad effort value, tool set changed, endpoint refusing the
        # request shape) would otherwise walk all 247 questions, spend the whole budget and produce
        # a complete set of failed records. The tool-set guard above raises inside this same handler,
        # so this is also what makes that guard able to stop anything.
        _max_consec = int(os.environ.get("EARTHAGENT_MAX_CONSECUTIVE_FAILURES", "3"))
        _tail = recs[-_max_consec:]
        if _max_consec > 0 and len(_tail) == _max_consec and not any(r.get("success") for r in _tail):
            print(f"aborting: {_max_consec} consecutive failures; last error: "
                  f"{str(recs[-1].get('error'))[:200]}", file=sys.stderr, flush=True)
            break
        await asyncio.sleep(1)                            # upstream's pause between questions
    ok = sum(1 for r in recs if r.get("success"))
    (a.output_dir / "_summary.json").write_text(json.dumps({"n": len(recs), "success": ok, "model": a.model,
                                                            "reasoning_effort": effort}, indent=2))
    print(json.dumps({"n": len(recs), "success": ok}))
    return 0 if ok == len(recs) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--only", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model", default=os.environ.get("EARTHAGENT_MODEL") or os.environ.get("BACKBONE_MODEL", "gpt-5.6-sol"))
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
