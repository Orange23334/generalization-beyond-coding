#!/usr/bin/env python3
"""Find benchmarks in the same name-family that the watchlist holds only one member of.

The corpus can know about a benchmark that the watchlist does not, and the only trace is a name
glued to a suffix: rows measured on `OSWorld-G` (a grounding dataset) get attributed to OSWorld,
and public leaderboards labelled `tau-bench` are topped by `tau2-bench` numbers.

That trace is mechanically findable. `alias_hit` already decides whether a name occurs as itself or
as part of a longer token; inverting it turns the guard into a discovery pass -- every place where a
tracked name appears glued to something else is a candidate sibling. Frequency across the corpus
separates a real benchmark from a typo: `OSWorld-Verified` appears in hundreds of papers, a stray
`OSWorld-ish` in one.

The mechanical half stops at "this token exists and is common". Whether a sibling is the SAME
benchmark under a later name (OSWorld-Verified: same 369 tasks, repaired evaluators), a genuinely
different benchmark (OSWorld-G, tau2-bench), or not a benchmark at all (a method named after one)
is a reading task, judged with the surrounding sentences quoted.
"""
import os, re, sys, json, glob
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
D = config.D
sys.path.insert(0, str(config.HERE))
from _audit_t1_v3 import alias_hit                                # noqa: E402
BASE = config.BASE
STRONG = config.MODEL
KEYS = config.api_keys()
FT = f"{D}/_p2_fulltext"
VERSION = "fv1"

# A sibling name is the tracked name plus a suffix of this shape. Restricting the glue keeps
# ordinary English out: "OSWorld-G" and "tau2-bench" qualify, "OSWorldish" does not.
GLUE = re.compile(r'^[-_]?(?:v?\d+(?:\.\d+)?|[A-Z][A-Za-z0-9]{0,14}|\d+[A-Za-z]{0,6})$')

P = """Benchmark we track: "{bench}"
Its defining paper: {paper}

These papers CITE it, and their titles announce something named after it. Title and abstract follow.

{cands}

For each name, decide what it is:

  same_benchmark    -- the SAME task set under a later or fuller name. An official revision that
                       fixes evaluators or configuration is still the same benchmark
                       (OSWorld-Verified is OSWorld with repaired checkers, same 369 tasks).
  sibling_benchmark -- a DIFFERENT benchmark sharing the name stem: a different task set, a
                       different modality, or a different measurement target. OSWorld-G is a GUI
                       grounding dataset; tau2-bench is a dual-control environment with its own
                       domain. Results on these must never be pooled with ours.
  subset            -- an explicitly named split or subset OF our benchmark.
  not_a_benchmark   -- a method, a model, a leaderboard, a library named after it.
  unclear           -- the sentences do not settle it.

Return ONLY JSON:
{{"variants": [
   {{"name": string,               // copy exactly as given
     "verdict": "same_benchmark|sibling_benchmark|subset|not_a_benchmark|unclear",
     "reason": string,             // one clause, quoting the wording you used
     "should_track_separately": bool   // true when it is a benchmark we do not already track
   }}
  ]}}"""


def llm(prompt, maxtok=2600):
    last = None
    for k in KEYS * 3:
        try:
            return litellm.completion(model=STRONG, api_key=k, api_base=BASE, timeout=240,
                                      messages=[{"role": "user", "content": prompt}],
                                      max_tokens=maxtok).choices[0].message.content
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"LLM failed: {last[:150]}")


def harvest():
    """Every citing paper whose TITLE announces a benchmark named after one of ours.

    Scanning every cached full text for a tracked name glued to a suffix is slow and is the wrong
    signal: a name appearing mid-paragraph says someone mentioned a sibling, not that a sibling
    exists, so nearly every hit needs a judgment to discard.

    A sibling benchmark's DEFINING paper cites the benchmark it is named after -- it has to, to
    say what it extends. So it is already in the fetched list of citing papers, with its title and
    abstract. Searching those is far smaller, and the signal is far sharper: a title reading
    "OSWorld-MCP: Benchmarking MCP Tool Invocation in Computer-Use Agents" IS the defining paper,
    and arrives with its arXiv id attached.
    """
    recs, out = {}, defaultdict(list)
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try: d = json.load(open(f))
        except Exception: continue
        if d.get("paperId"):
            recs[d["benchmark"]] = d
    tracked = set()
    for d in recs.values():
        for a in (d.get("aliases") or []):
            if a: tracked.add(re.sub(r'[^a-z0-9]', '', a.lower()))

    GREEK = {"τ": "tau", "α": "alpha", "β": "beta", "π": "pi", "μ": "mu", "σ": "sigma",
             "λ": "lambda", "γ": "gamma", "δ": "delta", "ρ": "rho", "θ": "theta"}

    def fold(x):
        for g, r in GREEK.items():
            x = x.replace(g, r)
        return x

    def variant_re(a):
        """A regex matching this name with something INSERTED, not only appended.

        A sibling is not always `name + suffix`. tau-bench's sibling is written `tau2-Bench`: the
        marker sits BETWEEN the name's two tokens, so a suffix search finds nothing. Matching
        on the token skeleton -- the name's alphanumeric pieces, in order, with room between them
        -- catches both shapes, and requiring the match to normalise to something longer than the
        name itself is what makes it a VARIANT rather than the name itself.
        """
        toks = [t for t in re.split(r'[^A-Za-z0-9]+', fold(a)) if t]
        if not toks:
            return None
        body = r'[A-Za-z0-9^_.+-]{0,8}'.join(re.escape(t) for t in toks)
        return re.compile(body + r'[A-Za-z0-9^_.+-]{0,12}', re.I)
    print(f"{len(recs)} benchmarks with citers to scan")
    for b, d in recs.items():
        aliases = [a for a in (d.get("aliases_attested") or d.get("aliases") or []) if a and len(a) >= 4]
        try:
            cs = json.load(open(f"{D}/_p2_citers/{d['paperId']}.json"))
        except Exception:
            continue
        for c in cs:
            cp = c.get("citingPaper") or {}
            title = cp.get("title") or ""
            abstract = cp.get("abstract") or ""
            # Title AND abstract. Titles alone miss siblings such as OSWorld-G and
            # OSWorld-Verified, which appear in abstracts and not in titles: a sibling is usually
            # announced by the papers that USE it, not by a title.
            for field, txt0 in (("title", title), ("abstract", abstract)):
                txt = fold(txt0)
                found = False
                for a0 in aliases:
                    pat = variant_re(a0)
                    if not pat:
                        continue
                    akey = re.sub(r'[^a-z0-9]', '', fold(a0).lower())
                    for mm in pat.finditer(txt):
                        name = mm.group(0).rstrip('.,;:)')
                        nk = re.sub(r'[^a-z0-9]', '', name.lower())
                        # Longer than the name itself, and not a benchmark we already track.
                        if nk == akey or nk in tracked or len(nk) <= len(akey):
                            continue
                        out[b].append({
                            "name": name, "seen_in": field, "title": title[:160],
                            "arxiv": (cp.get("externalIds") or {}).get("ArXiv"),
                            "context": re.sub(r'\s+', ' ', txt[max(0, mm.start() - 200): mm.end() + 260]),
                            "citations": cp.get("citationCount")})
                        found = True
                        break
                    if found: break
    return {b: v for b, v in out.items() if v}, recs


def main():
    cands, recs = harvest()
    tot = sum(len(v) for v in cands.values())
    print(f"\n{tot} candidate sibling benchmarks announced in citing-paper titles, "
          f"across {len(cands)} of ours\n")
    jobs = []
    for b, v in cands.items():
        by = defaultdict(list)
        for x in v:
            by[re.sub(r'[^a-z0-9]', '', x["name"].lower())].append(x)
        # How many distinct papers use the name is the strongest signal that it is real rather
        # than a typo or an English word that happens to contain the stem.
        uniq = sorted(({**g[0], "n_papers": len({y.get("arxiv") for y in g})}
                       for g in by.values()), key=lambda x: -x["n_papers"])
        jobs.append((b, [x for x in uniq if x["n_papers"] >= 2][:8] or uniq[:3]))
    if "--harvest-only" in sys.argv:
        for b, v in sorted(jobs, key=lambda x: -max((y['n_papers'] for y in x[1]), default=0))[:34]:
            print(f"  {b[:30]:32} {[(x['name'], x['n_papers']) for x in v][:4]}")
        json.dump({b: v for b, v in jobs}, open(f"{D}/_variant_candidates.json", "w"),
                  indent=1, ensure_ascii=False)
        print(f"\n-> {D}/_variant_candidates.json")
        return
    path = f"{D}/_name_variants.json"
    have = json.load(open(path)) if os.path.exists(path) else {}
    jobs = [j for j in jobs if have.get(j[0], {}).get("version") != VERSION]

    # Stop here when no endpoint or key is configured: a failed call is caught below and stored
    # as an error entry.
    config.require_endpoint()
    config.api_key()

    def one(b, top):
        cands = "\n\n".join(
            f"- {x['name']}   (used by {x.get('n_papers')} papers; e.g. arXiv {x.get('arxiv')})\n"
            f"    paper title: {x['title']}\n    context: \"{x.get('context','')[:400]}\""
            for x in top)
        try:
            o = json.loads(re.search(r'\{.*\}', llm(P.format(
                bench=b, paper=(recs.get(b) or {}).get("resolved_paper"), cands=cands)), re.S).group(0))
        except Exception as e:
            return b, {"error": str(e)[:90]}
        return b, {"version": VERSION, "variants": o.get("variants") or [],
                   "candidates": top}

    with ThreadPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(one, b, t) for b, t in jobs]):
            b, o = fut.result(); have[b] = o
            sib = [v for v in (o.get("variants") or [])
                   if v.get("verdict") == "sibling_benchmark" and v.get("should_track_separately")]
            if sib:
                print(f"  {b[:34]:36} untracked sibling benchmark: {[v['name'] for v in sib]}")
    json.dump(have, open(path, "w"), indent=1, ensure_ascii=False)
    c = Counter(v.get("verdict") for x in have.values() for v in (x.get("variants") or []))
    print(f"\n{sum(c.values())} names judged: {dict(c)}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
