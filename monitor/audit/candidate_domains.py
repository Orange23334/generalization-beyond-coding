"""Group the shortlist by domain, and rank within each group.

The point of the shortlist is to choose what to run. Several dozen benchmarks are too many to
choose from as one list, and the choice is not really "which is best" -- it is "one per area, so
the result says something about generalisation rather than about one kind of task". That needs
the benchmarks bucketed by what they measure, and ordered inside each bucket by how much running
one would tell.

The `domain` field cannot do the bucketing. It is free text written per benchmark, ranging from
`science` to a 200-character sentence; grouping it by string gives almost one group per benchmark.

So the label is judged, not matched (PRINCIPLES.md: what a benchmark measures is a semantic
question, asked of a model that reads the actual text and never of a keyword table). One call
covers the whole shortlist, and the answer is stored so the grouping is stable between rebuilds
and can be audited or overridden by hand.

The ranking inside a group is NOT judged. It is arithmetic over facts the audit already holds,
and every component is emitted beside the score so a reader can see why something is first and
disagree with the weighting:

  has a multi-agent opponent      the result this audit exists to produce
  a coding agent is already in    somebody has run the head-to-head; nothing to reproduce
    the opponent's own table
  the opponent's code was probed  an opponent that cannot be run is not an opponent
    and found to implement it
  the benchmark is not saturated  no headroom, no signal
  more independent opponents      one number is an anecdote

    python candidate_domains.py            # judge and write _candidate_domains.json
    python candidate_domains.py --report   # print the grouping without calling anything
"""
import json
import os
import re
import sys

import config

D = config.D
OUT = f"{D}/_candidate_domains.json"

# Fixed on purpose: a taxonomy the model invents per run is not a grouping one can choose a
# benchmark from -- the buckets have to mean the same thing on the next run. Sized so that a
# bucket is a decision: the buckets split on what the difficulty actually is.
DOMAINS = [
    # web, GUI, OS
    "web agents (live sites)",
    "web agents (simulated sites)",
    "desktop & OS control",
    "mobile & GUI grounding",
    "spreadsheets & office documents",
    # software
    "software engineering",
    "offensive security & CTF",
    "vulnerability repair",
    # science
    "chemistry & drug design",
    "physics & engineering simulation",
    "earth & environmental science",
    "scientific literature & research assistance",
    "equation & symbolic discovery",
    "science exams & textbook problems",
    "embodied & interactive science",
    # math and formal
    "competition & formal mathematics",
    "logic & deductive reasoning",
    "temporal reasoning",
    # knowledge and retrieval
    "open-domain factual QA",
    "retrieval quality & reranking",
    "knowledge bases & graph QA",
    "deep research & agentic search",
    "multi-hop & long-form QA",
    # context and memory
    "long-context reasoning",
    "agent memory",
    # data
    "tables & structured data QA",
    "text-to-SQL & databases",
    "data analysis & code-driven analytics",
    "operations research & optimization",
    # multimodal
    "document & visual RAG",
    "charts, figures & posters",
    "high-resolution visual perception",
    "multimodal search",
    "visual & diagrammatic reasoning",
    # applied verticals
    "clinical & medical QA",
    "medical agents & records",
    "finance & financial documents",
    "law & regulation",
    # language
    "instruction following",
    "creative & long-form writing",
    "evaluation & reward modelling",
    "dialogue & task-oriented conversation",
    "summarisation & science communication",
    # tools
    "tool use & function calling",
    "general reasoning & knowledge",
]

PROMPT = """You are grouping benchmarks so a researcher can pick one per area to run a coding
agent on. Assign each benchmark exactly one domain from this closed list, and nothing else:

{domains}

Judge by what the benchmark MEASURES, not by the surface words in its name. A benchmark about
answering questions over financial tables is "data analysis & tables" if the difficulty is the
table, and "finance & business" if the difficulty is the domain knowledge -- say which one it is
and put it there. When a benchmark spans two, pick the one a reader choosing what to run would
look under.

Return ONLY JSON: {{"assignments": [{{"benchmark": "<the exact name given>", "domain": "<one from
the list>", "why": "<at most 12 words>"}}]}}

Benchmarks:
{items}"""


def _load(p, default):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def rank_score(b):
    """How much running this one would tell us. Arithmetic over facts, with its own breakdown.

    Deliberately not a single opaque number: `parts` goes onto the record and onto the page, so a
    reader can see that a benchmark leads because a coding agent is already in its opponent's
    table rather than because of some weighting they cannot inspect.
    """
    rows = b.get("rows") or []
    parts = {}
    if any(r.get("cmp") == "mas" or r.get("is_multi_agent") or r.get("t") == "multi_agent"
           for r in rows):
        parts["multi-agent opponent"] = 3.0
    elif rows:
        parts["single-agent opponent"] = 1.5
    if b.get("head_to_head") or any((r.get("settled") or {}).get("head_to_head") for r in rows):
        # Somebody has already run the coding agent against this opponent, on one protocol, in one
        # table. That is worth more than any opponent we would have to stand up ourselves.
        parts["head-to-head already published"] = 3.0
    probed = sum(1 for r in rows if (r.get("settled") or {}).get("repo_coverage") in ("full", "partial")
                 or r.get("rv") in ("R1", "R2"))
    if probed:
        parts["opponent's code was probed"] = min(2.0, 0.7 * probed)
    rv = b.get("run_value") or {}
    if rv.get("saturated"):
        parts["saturated"] = -2.0
    n_ind = len({str(r.get("arxiv") or r.get("pk")) for r in rows if r.get("arxiv") or r.get("pk")})
    if n_ind > 1:
        parts["opponents from independent papers"] = min(1.5, 0.5 * (n_ind - 1))
    if not rows:
        parts["no opponent"] = -5.0
    return round(sum(parts.values()), 2), parts


def judge(names):
    """One call, whole shortlist. Returns {benchmark: (domain, why)}."""
    sys.path.insert(0, str(config.HERE))
    import litellm
    items = "\n".join(f"- {n['name']}\n    domain text: {str(n.get('domain') or '')[:220]}\n"
                      f"    metric: {str(n.get('primary_metric_group') or n.get('primary_metric') or '')[:60]}"
                      for n in names)
    p = PROMPT.format(domains="\n".join(f"  - {d}" for d in DOMAINS), items=items)
    r = litellm.completion(model=config.MODEL, api_key=config.api_key(0),
                           api_base=config.require_endpoint(),
                           messages=[{"role": "user", "content": p}], max_tokens=8000, timeout=300)
    txt = r.choices[0].message.content
    m = re.search(r"\{.*\}", txt, re.S)
    got = json.loads(m.group(0))["assignments"]
    u = r.usage
    print(f"  judged {len(got)} benchmarks | in {u.prompt_tokens} out {u.completion_tokens}")
    return {a["benchmark"]: (a["domain"], a.get("why", "")) for a in got}


def main():
    cand = _load(f"{D}/_candidate_set.json", {})
    bs = cand.get("benchmarks") or []
    if not bs:
        sys.exit("no candidate set; run candidate_set.py first")

    prior = _load(OUT, {}).get("domains") or {}
    report = "--report" in sys.argv
    todo = [b for b in bs if b["name"] not in prior]
    if todo and not report:
        print(f"judging {len(todo)} benchmark(s) not yet assigned")
        prior.update({k: {"domain": v[0], "why": v[1]} for k, v in judge(todo).items()})

    out, groups = {}, {}
    for b in bs:
        dom = (prior.get(b["name"]) or {}).get("domain") or "unassigned"
        score, parts = rank_score(b)
        out[b["name"]] = {"domain": dom, "why": (prior.get(b["name"]) or {}).get("why", ""),
                          "score": score, "parts": parts}
        groups.setdefault(dom, []).append((score, b["name"]))

    if not report:
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump({"version": "cd2", "domains": prior, "ranked": out}, fh,
                      ensure_ascii=False, indent=1)
        print(f"wrote {OUT}")

    for dom in sorted(groups, key=lambda d: -len(groups[d])):
        rows = sorted(groups[dom], key=lambda x: -x[0])
        print(f"\n{dom}  ({len(rows)})")
        for sc, n in rows[:6]:
            bits = ", ".join(out[n]["parts"]) or "—"
            print(f"   {sc:5.1f}  {n[:44]:46} {bits[:60]}")


if __name__ == "__main__":
    main()
