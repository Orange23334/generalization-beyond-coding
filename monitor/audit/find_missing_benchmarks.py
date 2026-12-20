#!/usr/bin/env python3
"""Benchmarks the literature talks about that our watchlist does not contain.

The variant pass finds siblings of names already tracked. It is blind by construction to a
benchmark that shares no name with anything on the list. That is a gap in the list itself, and
until it is measured nobody knows whether the list covers its field or a corner of it.

The signal is cheap and already downloaded. A benchmark paper announces itself in its title, in one
of a few shapes -- "TableBench: A Comprehensive and Complex Benchmark for Table Question Answering",
"AgentBench: Evaluating LLMs as Agents" -- and the citing papers fetched for the benchmarks that
ARE tracked are drawn from exactly the literature a missing benchmark would live in. So: read the
titles, take the announced name, and subtract what is already tracked.

Purely mechanical, and deliberately over-inclusive: it ranks candidates by how many of our
benchmarks' citation graphs they appear in and by their own citation count, and leaves the decision
of what belongs on the watchlist to a human. Its output is a measurement of the gap, not a proposal
to fill it automatically.
"""
import os, re, sys, json, glob
from collections import Counter, defaultdict
import config

D = config.D

# A title that announces a benchmark. The colon form carries the name; the trailing form
# ("... : a benchmark for ...") confirms it is one rather than a model or a method.
NAME_COLON = re.compile(r'^\s*([A-Za-z][A-Za-z0-9][A-Za-z0-9._+^-]{1,28})\s*[:：]')
IS_BENCH = re.compile(r'\b(benchmark|evaluation suite|eval suite|test ?bed|leaderboard|'
                      r'dataset for evaluat|evaluating|a suite of)\b', re.I)
# Names whose shape alone marks them a benchmark even without the word in the title.
BENCHY = re.compile(r'(bench|eval|arena|gym|world|suite|qa|test)$', re.I)
SKIP = re.compile(r'^(a|an|the|on|in|towards?|toward|how|why|what|when|can|do|does|is|are|we|our|'
                  r'this|these|using|from|beyond|rethinking|revisiting|scaling|learning|'
                  r'improving|understanding|exploring|evaluating|benchmarking)$', re.I)


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or '').lower())


def main():
    tracked = set()
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try: d = json.load(open(f))
        except Exception: continue
        tracked.add(norm(re.split(r'[(（:]', d.get("benchmark", ""))[0]))
        for a in (d.get("aliases") or []):
            tracked.add(norm(a))
    try:
        for x in json.load(open(f"{D}/_website_data.json")):
            tracked.add(norm(re.split(r'[(（:]', x.get("benchmark", ""))[0]))
    except Exception:
        pass
    tracked.discard("")
    print(f"{len(tracked)} tracked names (benchmarks + aliases)")

    seen_in = defaultdict(set)          # candidate -> {our benchmarks whose citers mention it}
    meta = {}
    for f in glob.glob(f"{D}/_p2_citers/*.json"):
        pid = os.path.basename(f)[:-5]
        try: cs = json.load(open(f))
        except Exception: continue
        for c in cs:
            cp = c.get("citingPaper") or {}
            t = cp.get("title") or ""
            m = NAME_COLON.match(t)
            if not m:
                continue
            name = m.group(1).rstrip('.,;')
            if SKIP.match(name) or len(name) < 3:
                continue
            rest = t[m.end():]
            # Either the title says it is a benchmark, or the name itself is benchmark-shaped.
            if not (IS_BENCH.search(rest) or BENCHY.search(name)):
                continue
            k = norm(name)
            if not k or k in tracked:
                continue
            seen_in[k].add(pid)
            if k not in meta or (cp.get("citationCount") or 0) > (meta[k].get("citations") or 0):
                meta[k] = {"name": name, "title": t[:150],
                           # The abstract says what the thing IS -- a task set, a toolkit, a
                           # method -- which a title often leaves ambiguous. It costs nothing:
                           # it is already in the fetched metadata of the citing papers.
                           "abstract": (cp.get("abstract") or "")[:700],
                           "arxiv": (cp.get("externalIds") or {}).get("ArXiv"),
                           "citations": cp.get("citationCount"), "year": cp.get("year")}
    rows = sorted(((len(v), meta[k].get("citations") or 0, k) for k, v in seen_in.items()),
                  key=lambda r: (-r[0], -r[1]))
    print(f"\n{len(rows)} benchmark-shaped names announced in our citers' titles and NOT tracked\n")
    print(f"{'name':26}{'#our-graphs':>12}{'cites':>7}  title")
    for n_graphs, cites, k in rows[:60]:
        m = meta[k]
        print(f"{m['name'][:25]:26}{n_graphs:>12}{cites:>7}  {m['title'][:74]}")
    out = {k: {**meta[k], "n_our_graphs": len(v), "seen_via": sorted(v)[:5]}
           for k, v in seen_in.items()}
    json.dump(out, open(f"{D}/_missing_benchmarks.json", "w"), indent=1, ensure_ascii=False)
    strong = sum(1 for r in rows if r[0] >= 3)
    print(f"\nappearing in >=3 of our benchmarks' citation graphs: {strong}")
    print(f"-> {D}/_missing_benchmarks.json")


if __name__ == "__main__":
    main()
