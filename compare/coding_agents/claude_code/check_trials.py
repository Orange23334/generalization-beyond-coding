#!/usr/bin/env python3
"""Check finished Claude Code trials against the settings of the second configuration; also the smoke gate.

Per trial (trace.ClaudeTrial):
  init     the stream-json init event exists; Claude Code version = the pinned one; model = the main model;
           permission mode bypassPermissions; no MCP server; web tools absent on a closed benchmark, present on an open one
  memory   no CLAUDE.md / AGENTS.md / memory content was loaded
  prompt   the first user message of the transcript equals the task's instruction.md byte for byte
  effort   every main-chain turn ran at effort medium (the transcript records it per turn)
  purity   every main-chain reply came from the main model; every model in modelUsage is the main or the small model;
           no model_refusal_fallback event (Claude Code's own switch to another model after a refusal)
  switch   the trial ran with CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1 (the agent env Harbor records in result.json)
  web      closed benchmark: zero WebSearch / WebFetch calls, main chain and subagents; open benchmark: counted
  outcome  no exception and a verifier reward (smoke), or the classification of infra.classify
  cost     Anthropic list price (cost.trial_cost)
Smoke gate: every check passes on every trial, and on an open benchmark with WebSearch allowed at least one
WebSearch call completed somewhere in the job (GISA).

    python -m compare.coding_agents.claude_code.check_trials --benchmark gisa --job <job dir> [--smoke] [--json out.json]

Python 3.8+, standard library only (reads second_configuration.json for the pinned settings).
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))
from compare import paths  # noqa: E402
from compare.coding_agents.claude_code.trace import ClaudeTrial  # noqa: E402
from compare.coding_agents.claude_code import cost as claude_cost  # noqa: E402
from compare.coding_agents.claude_code import infra as claude_infra  # noqa: E402

SPEC = json.load(open(os.path.join(HERE, "second_configuration.json")))
from compare.coding_agents.claude_code.adapter import REFUSAL_FALLBACK_SWITCH  # noqa: E402  (the switch adapter.agent_args sets)
EXTRA_DISALLOWED = []   # --extra-disallowed: tools a route disallows on purpose (e.g. WebSearch on a route without hosted search)


def task_dir_of(trial, result):
    p = ((result.get("config") or {}).get("task") or {}).get("path")
    if not p:
        return None
    for base in (os.getcwd(), str(paths.WORK), os.path.dirname(os.path.dirname(os.path.dirname(trial)))):
        q = p if os.path.isabs(p) else os.path.join(base, p)
        if os.path.isfile(os.path.join(q, "instruction.md")):
            return q
    return None


SERPER_TOOL = "mcp__serper__web_search"   # an MCP search tool named `serper` (run_stages.py --mcp-config)


def check_trial(trial, bench, main_model, small_model, version, search="native"):
    res = {}
    try:
        res = json.load(open(os.path.join(trial, "result.json")))
    except (OSError, ValueError):
        pass
    ct = ClaudeTrial(trial)
    spec = SPEC["benchmarks"][bench]
    web_open = spec["web"] == "live"
    disallowed = set(spec.get("extra_disallowed_tools") or []) | set(EXTRA_DISALLOWED)
    out = {"trial": os.path.basename(trial), "checks": {}, "notes": []}
    c = out["checks"]
    init = ct.init_event or {}
    tools = set(init.get("tools") or [])
    c["init_present"] = bool(init)
    c["version"] = init.get("claude_code_version") == version
    c["init_model"] = init.get("model") == main_model
    c["permission_mode"] = init.get("permissionMode") == "bypassPermissions"
    mcp = init.get("mcp_servers") or []
    if web_open and search == "serper":
        # the MCP search tool in WebSearch's place: exactly that one MCP server, connected; WebSearch off, WebFetch on
        c["mcp_serper_connected"] = [(m.get("name"), m.get("status")) for m in mcp] == [("serper", "connected")]
        c["web_tools_offered"] = "WebFetch" in tools and SERPER_TOOL in tools and "WebSearch" not in tools
    else:
        c["no_mcp"] = not mcp
        if web_open:
            c["web_tools_offered"] = all(t in tools for t in ("WebSearch", "WebFetch") if t not in disallowed)
        else:
            c["web_tools_absent"] = not (tools & {"WebSearch", "WebFetch", SERPER_TOOL})
    c["no_memory_loaded"] = not ct.memory_loaded
    td = task_dir_of(trial, res)
    if td:
        with open(os.path.join(td, "instruction.md"), encoding="utf-8") as fh:
            want = fh.read()
        got = ct.first_user_text
        c["prompt_identical"] = got == want
        if got is not None and got != want:
            out["notes"].append("prompt differs: got %d chars, want %d" % (len(got), len(want)))
    else:
        out["notes"].append("task dir not found; prompt not compared")
    eff = ct.efforts
    c["effort_medium"] = eff == ["medium"]
    allowed_models = {main_model, small_model}
    c["main_chain_main_model"] = set(ct.main_models) <= {main_model} and bool(ct.main_models)
    c["models_subset"] = set(ct.models_seen) <= allowed_models
    if not c["models_subset"]:
        out["notes"].append("models seen: %s" % ct.models_seen)
    fb = ct.refusal_fallbacks
    c["no_refusal_fallback"] = not fb
    out["refusal_fallbacks"] = len(fb)
    agent_env = ((res.get("config") or {}).get("agent") or {}).get("env") or {}
    c["refusal_fallback_off"] = agent_env.get(REFUSAL_FALLBACK_SWITCH) == "1"
    webs = ct.web_calls
    out["web_calls"] = len(webs)
    out["web_searches_completed"] = ct.web_searches_completed
    if not web_open:
        c["no_web_calls"] = not webs
    ex = (res.get("exception_info") or {}).get("exception_type")
    rew = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    out["exception"] = ex
    out["reward"] = rew
    out["infra"] = list(claude_infra.classify(trial, res, allowed_models)) if res else ["review", "no result.json"]
    out["refused"] = ct.refused
    out["final_message_source"] = ct.final_message_source
    try:
        cr = claude_cost.trial_cost(ct)
        out["list_usd"], out["paper_usd"] = cr["list_usd"], cr["paper_usd"]
        out["client_usd"] = cr["client_total_cost_usd"]
    except claude_cost.UnknownModel as e:
        out["notes"].append(str(e))
        c["priced"] = False
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=sorted(SPEC["benchmarks"]))
    ap.add_argument("--job", action="append", default=[], help="a Harbor job dir (repeatable)")
    ap.add_argument("--trial", action="append", default=[])
    ap.add_argument("--main-model", default=SPEC["main_model_id"])
    ap.add_argument("--small-model", default=SPEC["small_model"])
    ap.add_argument("--version", default=SPEC["claude_code_version"])
    ap.add_argument("--smoke", action="store_true", help="also require no exception and a reward on every trial")
    ap.add_argument("--extra-disallowed", action="append", default=[],
                    help="a web tool the route disallows on purpose (a route without hosted search: WebSearch); repeatable")
    ap.add_argument("--search", choices=("native", "serper"), default="native",
                    help="serper: the open benchmarks run with an MCP search tool named serper in WebSearch's place")
    ap.add_argument("--json")
    a = ap.parse_args()
    EXTRA_DISALLOWED.extend(a.extra_disallowed)
    trials = list(a.trial)
    for j in a.job:
        trials += sorted(os.path.dirname(p) for p in glob.glob(os.path.join(j, "*", "result.json")))
    if not trials:
        print("no trials found")
        return 2
    recs, bad = [], 0
    for t in trials:
        r = check_trial(t, a.benchmark, a.main_model, a.small_model, a.version, a.search)
        if a.smoke:
            r["checks"]["finished_with_reward"] = r["exception"] is None and r["reward"] is not None
        fails = [k for k, v in r["checks"].items() if v is False]
        bad += bool(fails)
        recs.append(r)
        print("  %-38s %s  reward=%s web=%d searches=%d list=$%s %s%s" % (
            r["trial"][:38], "ok  " if not fails else "FAIL", r["reward"], r["web_calls"],
            r["web_searches_completed"], r.get("list_usd"), ("failed: " + ",".join(fails)) if fails else "",
            ("; " + "; ".join(r["notes"])) if r["notes"] else ""))
    spec = SPEC["benchmarks"][a.benchmark]
    gate_search = None
    if a.smoke and spec["web"] == "live" and ("WebSearch" not in (spec.get("extra_disallowed_tools") or [])
                                              or a.search == "serper") \
            and spec.get("smoke_requires_search"):
        gate_search = sum(r["web_searches_completed"] for r in recs) >= 1
    total = sum(r.get("list_usd") or 0 for r in recs)
    print("%s: %d trial(s), %d failing a check; list cost $%.4f (mean $%.4f)%s" % (
        a.benchmark, len(recs), bad, total, total / len(recs),
        "" if gate_search is None else "; %s completed in the job: %s" % (
            "Serper search" if a.search == "serper" else "WebSearch", "yes" if gate_search else "NO")))
    if a.json:
        json.dump({"benchmark": a.benchmark, "trials": recs, "list_usd": total}, open(a.json, "w"), indent=1)
    return 1 if (bad or gate_search is False) else 0


if __name__ == "__main__":
    sys.exit(main())
