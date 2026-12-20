#!/usr/bin/env python3
"""Cost of Claude Code trials at Anthropic list prices. Never mixed with the gpt-5.6-sol tariff.

The Codex column is priced at the sol tariff ($10 / $1 cached / $60 per M) from result.json token
counts. That formula must not be reused here: Harbor's claude-code adapter stores
n_input_tokens = uncached input + cache reads + cache WRITES, so it would bill cache writes as plain
input at the wrong model's price. This module prices Claude trials from Claude Code's own records.

SOURCES, in order:
  1. the final stream-json `result` event's `modelUsage` (per model: input, output, cache reads,
     cache writes split into 5-minute and 1-hour entries, web search requests). It covers every
     API call Claude Code made, including side calls that leave no transcript (WebFetch page
     processing on the small model, the WebSearch call itself);
  2. else the transcripts (main + subagents), usage per message id, last value wins;
  3. else Harbor's result.json agent_result (no cache-write split: flagged `approx`).

PRICES (USD per million tokens; Anthropic's published list prices as of November 2026):
  claude-opus-5-5   input 4.00, output 20.00, cache read 0.20, cache write 5 min 1.25x input (5.00),
                    1 h 2x input (8.00); one rate card at every prompt length (1M window).
  claude-haiku-5-5  input 0.10, output 0.50 when the prompt is <= 100K tokens; 0.50 / 2.50 above;
                    cache read 0.1x, writes 1.25x (5 min) / 2x (1 h) of the applicable input rate.
  web search        10 USD per 1,000 searches (check the provider's pricing page before relying on it).
Claude Code's own estimate (`total_cost_usd`, also `costUSD` per model) uses the same list prices
(for example, with Claude Code 2.1.319: 0.062603 = 6 x 4 + 11,800 x 5 + 11,795 x 0.2 + 61 x 20, per M);
it is reported beside the list cost computed here as a cross-check only.

TWO CONVENTIONS are reported for every trial:
  list   Anthropic list prices as above (cache writes at their premium, reads at 0.05x for Opus).
  paper  the paper's convention for the cost column: cached input at 10% of the input rate, every
         other input token (uncached and cache writes) at the input rate, output at the output
         rate, plus search fees. Comparable in construction with the Codex column.

    python -m compare.coding_agents.claude_code.cost <trial_dir> [<trial_dir> ...]     per trial
    python -m compare.coding_agents.claude_code.cost --job <job_dir> [--json out.json]  every trial of a job, and the total

Python 3.8+, standard library only.
"""
import argparse
import glob
import json
import os
import sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from compare.coding_agents.claude_code.trace import ClaudeTrial  # noqa: E402

M = 1e-6
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20,
                        "cw5m_mult": 1.25, "cw1h_mult": 2.0},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read_mult": 0.1,
                         "cw5m_mult": 1.25, "cw1h_mult": 2.0,
                         "long": {"above_prompt_tokens": 100_000, "input": 0.50, "output": 2.50}},
}
WEB_SEARCH_USD_PER_1000 = 10.0
PAPER_CACHED_FACTOR = 0.10

# Other spellings of the same models (add the ids of your own route here).
ALIASES = {
    "anthropic/claude-opus-5-5": "claude-opus-5-5",
    "anthropic/claude-haiku-5-5": "claude-haiku-5-5",
}


class UnknownModel(ValueError):
    pass


def canonical(model):
    m = str(model or "")
    m = ALIASES.get(m, m)
    if m not in PRICES:
        # A date suffix or a [1m] tag on a known id is the same model; anything else is refused:
        # pricing an unknown model at some default rate gives a wrong cost without any sign of it.
        for k in PRICES:
            if m.startswith(k):
                return k
        raise UnknownModel("no Anthropic price for model %r" % model)
    return m


def _rates(model, prompt_tokens=None):
    p = PRICES[canonical(model)]
    inp, out = p["input"], p["output"]
    if "long" in p and prompt_tokens is not None and prompt_tokens > p["long"]["above_prompt_tokens"]:
        inp, out = p["long"]["input"], p["long"]["output"]
    # Opus 5.5 lists its cache read in dollars (0.20 = 0.05x); Haiku 5.5 as 0.1x the input rate.
    cr_mult = p["cache_read"] / p["input"] if "cache_read" in p else p["cache_read_mult"]
    return {"input": inp, "output": out, "cache_read": inp * cr_mult,
            "cw5m": inp * p["cw5m_mult"], "cw1h": inp * p["cw1h_mult"]}


def _price(tok, rates):
    lst = (tok["input"] * rates["input"] + tok["cache_read"] * rates["cache_read"]
           + tok["cw5m"] * rates["cw5m"] + tok["cw1h"] * rates["cw1h"]
           + tok["output"] * rates["output"]) * M
    paper = ((tok["input"] + tok["cw5m"] + tok["cw1h"]) * rates["input"]
             + tok["cache_read"] * rates["input"] * PAPER_CACHED_FACTOR
             + tok["output"] * rates["output"]) * M
    return lst, paper


def _zero():
    return {"input": 0, "cache_read": 0, "cw5m": 0, "cw1h": 0, "output": 0, "web_search": 0}


def _from_usage(u):
    """Token counts of one Messages API usage object (Anthropic convention: input excludes cache)."""
    cc = u.get("cache_creation") if isinstance(u.get("cache_creation"), dict) else {}
    cw = int(u.get("cache_creation_input_tokens") or 0)
    c5, c1 = int(cc.get("ephemeral_5m_input_tokens") or 0), int(cc.get("ephemeral_1h_input_tokens") or 0)
    if c5 + c1 != cw:          # no split recorded: Claude Code's default entries are 5-minute
        c5, c1 = cw - c1 if c1 <= cw else cw, min(c1, cw)
    stu = u.get("server_tool_use") if isinstance(u.get("server_tool_use"), dict) else {}
    return {"input": int(u.get("input_tokens") or 0), "cache_read": int(u.get("cache_read_input_tokens") or 0),
            "cw5m": c5, "cw1h": c1, "output": int(u.get("output_tokens") or 0),
            "web_search": int(stu.get("web_search_requests") or 0)}


def _from_model_usage(mu):
    cw = int(mu.get("cacheCreationInputTokens") or 0)
    c5 = mu.get("cacheCreationEphemeral5mInputTokens")
    c1 = mu.get("cacheCreationEphemeral1hInputTokens")
    split = c5 is not None and c1 is not None and int(c5) + int(c1) == cw
    return {"input": int(mu.get("inputTokens") or 0), "cache_read": int(mu.get("cacheReadInputTokens") or 0),
            "cw5m": int(c5) if split else cw, "cw1h": int(c1) if split else 0,
            "output": int(mu.get("outputTokens") or 0),
            "web_search": int(mu.get("webSearchRequests") or 0)}, split


def trial_cost(trial):
    """Cost record of one trial (a trial dir or a ClaudeTrial)."""
    ct = trial if isinstance(trial, ClaudeTrial) else ClaudeTrial(trial)
    rec = {"trial": ct.dir, "source": None, "approx": False, "models": {}, "list_usd": 0.0,
           "paper_usd": 0.0, "web_searches": 0, "search_usd": 0.0,
           "client_total_cost_usd": (ct.result_event or {}).get("total_cost_usd"), "notes": []}

    # Per-call transcript usage: needed for Haiku's prompt-length rate card, and as source 2.
    per_model_calls = {}
    for mid, (model, u, side) in ct.calls_by_message().items():
        per_model_calls.setdefault(model, []).append(_from_usage(u))

    mu = ct.model_usage
    if mu:
        rec["source"] = "modelUsage"
        for model, d in mu.items():
            tok, split = _from_model_usage(d)
            if not split and tok["cw5m"]:
                rec["notes"].append("%s: no 5m/1h split in modelUsage; cache writes priced as 5-minute" % model)
            rec["models"][model] = {"tokens": tok, "client_cost_usd": d.get("costUSD")}
    elif per_model_calls:
        rec["source"] = "transcripts"
        for model, calls in per_model_calls.items():
            tok = _zero()
            for c in calls:
                for k in tok:
                    tok[k] += c[k]
            rec["models"][model] = {"tokens": tok, "client_cost_usd": None}
    else:
        rj = os.path.join(ct.dir, "result.json")
        ar = {}
        if os.path.exists(rj):
            try:
                ar = (json.load(open(rj)).get("agent_result") or {})
            except ValueError:
                ar = {}
        if ar.get("n_input_tokens") is not None:
            rec["source"], rec["approx"] = "result.json", True
            model = (json.load(open(rj)).get("config", {}).get("agent", {}) or {}).get("model_name") or "claude-opus-5-5"
            n_in, n_c = int(ar.get("n_input_tokens") or 0), int(ar.get("n_cache_tokens") or 0)
            tok = _zero()
            tok.update(input=max(0, n_in - n_c), cache_read=n_c, output=int(ar.get("n_output_tokens") or 0))
            rec["models"][model] = {"tokens": tok, "client_cost_usd": ar.get("cost_usd")}
            rec["notes"].append("result.json only: cache writes cannot be separated from input")
        else:
            rec["source"] = "none"
            return rec

    for model, entry in rec["models"].items():
        tok = entry["tokens"]
        cm = canonical(model)
        calls = per_model_calls.get(model) or []
        if "long" in PRICES[cm] and calls:
            # Price recorded calls one by one on their own rate card; whatever modelUsage holds
            # beyond them (side calls without a transcript) at the base card.
            lst = paper = 0.0
            rest = dict(tok)
            for c in calls:
                prompt = c["input"] + c["cache_read"] + c["cw5m"] + c["cw1h"]
                a, b = _price(c, _rates(cm, prompt))
                lst, paper = lst + a, paper + b
                for k in rest:
                    rest[k] = rest[k] - c[k]
            if any(v < 0 for v in rest.values()):
                rest = {k: max(0, v) for k, v in rest.items()}
                rec["notes"].append("%s: transcript calls exceed modelUsage; remainder clipped" % model)
            a, b = _price(rest, _rates(cm, 0))
            lst, paper = lst + a, paper + b
        else:
            lst, paper = _price(tok, _rates(cm, 0))
        entry["list_usd"], entry["paper_usd"] = round(lst, 6), round(paper, 6)
        rec["list_usd"] += lst
        rec["paper_usd"] += paper
        rec["web_searches"] += tok["web_search"]

    if rec["source"] == "modelUsage" and not rec["web_searches"]:
        rec["web_searches"] = sum(c["web_search"] for cs in per_model_calls.values() for c in cs)
    rec["search_usd"] = rec["web_searches"] * WEB_SEARCH_USD_PER_1000 / 1000.0
    rec["list_usd"] = round(rec["list_usd"] + rec["search_usd"], 6)
    rec["paper_usd"] = round(rec["paper_usd"] + rec["search_usd"], 6)
    cc = rec["client_total_cost_usd"]
    if isinstance(cc, (int, float)) and cc > 0:
        rec["list_vs_client"] = round(rec["list_usd"] / cc, 4)
    return rec


def job_trials(job_dir):
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(job_dir, "*", "result.json")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trials", nargs="*")
    ap.add_argument("--job", action="append", default=[])
    ap.add_argument("--json", help="write every record here")
    a = ap.parse_args()
    dirs = list(a.trials)
    for j in a.job:
        dirs += job_trials(j)
    recs, tot_l, tot_p, bad = [], 0.0, 0.0, 0
    for d in dirs:
        try:
            r = trial_cost(d)
        except UnknownModel as e:
            print("  REFUSED %s: %s" % (d, e))
            bad += 1
            continue
        recs.append(r)
        tot_l += r["list_usd"]
        tot_p += r["paper_usd"]
        print("  %-60s list %8.4f  paper %8.4f  searches %3d  client %s  [%s]" % (
            os.path.basename(d)[:60], r["list_usd"], r["paper_usd"], r["web_searches"],
            r["client_total_cost_usd"], r["source"]))
    print("  TOTAL %d trial(s): list %.4f USD, paper %.4f USD%s" % (
        len(recs), tot_l, tot_p, ("; %d refused" % bad) if bad else ""))
    if a.json:
        json.dump({"trials": recs, "total_list_usd": round(tot_l, 6), "total_paper_usd": round(tot_p, 6),
                   "prices": PRICES, "web_search_usd_per_1000": WEB_SEARCH_USD_PER_1000},
                  open(a.json, "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
