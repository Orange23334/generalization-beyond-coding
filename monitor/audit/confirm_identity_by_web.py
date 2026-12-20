#!/usr/bin/env python3
"""Resolve the benchmarks whose defining paper the citation graph could not find.

Records that carry `needs_web_confirmation: true` and `flag: no_defining_paper` were flagged by the
resolver itself: a web check is their next step, and this stage runs it.

Why the citation graph misses them. The resolver takes candidates from Semantic Scholar and asks
which one INTRODUCES the benchmark, and its evidence is the candidate's title. `MedRisk` is
introduced by "RiskAgent: Synergizing Language Models with Validated Tools for Evidence-Based Risk
Prediction", whose title does not contain the string "MedRisk", so the resolver can answer "none of
the candidates appears to introduce it" with the right paper sitting in its own candidate list. A
benchmark is frequently named inside a paper that is named after its system, and the title cannot
show that.

So the question goes to the open web, where the answer is: which paper introduced this benchmark?
The answer is then checked against the candidate list the resolver already had, because a paper
that is on that list is one the citation graph already connected to this benchmark -- agreement
between two independent channels is worth more than either alone. A web answer that matches
nothing is recorded as `web_only`, not silently accepted.

    python confirm_identity_by_web.py --traces-first     # only records with runs under <data root>/compare_results/
    python confirm_identity_by_web.py --apply
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config                                                        # noqa: E402

D = config.D
AUD = f"{D}/_v3_audit"
CR = f"{D}/compare_results"
IDENT_VERSION = "wid1"
LLMC = f"{D}/_llm_cache"
_lk = threading.Lock()


def _ck(*p):
    return hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]


def cache_get(k):
    f = f"{LLMC}/{k}.json"
    if os.path.exists(f):
        try: return json.load(open(f))
        except Exception: return None
    return None


def cache_put(k, v):
    try: json.dump(v, open(f"{LLMC}/{k}.json", "w"), ensure_ascii=False)
    except Exception: pass


def jparse(s):
    m = re.search(r"\{.*\}", str(s or ""), re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except Exception:
        return None


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


P = """Which paper INTRODUCES the benchmark or evaluation set named below? Look it up.

  benchmark: {name}
  what it evaluates: {domain}
  reported state of the art: {sota}

A benchmark is often introduced inside a paper named after the SYSTEM it proposes, not after the
benchmark. "MedRisk-Qualitative" is introduced by a paper titled "RiskAgent: Synergizing Language
Models with Validated Tools for Evidence-Based Risk Prediction" -- searching for the benchmark's
name in paper titles finds nothing, which is why this question is being asked here.

It is also possible that this is not a benchmark with a defining paper at all: a shared task with
only a website, a dataset release, a challenge series, or an evaluation set assembled by whoever
ran it. Say so rather than picking the nearest paper.

The citation graph already produced these candidates. If one of them is the answer, say which --
that is two independent channels agreeing:

{cands}

Reply with JSON only:
{{"kind": "paper" | "shared_task_or_challenge" | "dataset_release" | "no_defining_paper",
  "title": "<the paper's exact title>" or null,
  "arxiv": "<arXiv id>" or null,
  "matches_candidate": <0-based index into the list above> or null,
  "confidence": 0.0-1.0,
  "why": "<one sentence citing what you found>"}}"""


def confirm(d):
    name = d["benchmark"]
    cands = d.get("candidates") or []
    ck = _ck("webident", IDENT_VERSION, name)
    got = cache_get(ck)
    if got is None:
        try:
            from resolve_external import hosted_search
        except Exception:
            return None
        listing = "\n".join(f"  [{i}] {str(c)[:130]}" for i, c in enumerate(cands[:12])) or "  (none)"
        try:
            text, opened = hosted_search(P.format(
                name=name[:140], domain=str(d.get("domain") or d.get("benchmark"))[:120],
                sota=str(d.get("sota"))[:100], cands=listing), timeout=220)
        except Exception:
            return None
        got = jparse(text) or {}
        got["_opened"] = list(opened or [])[:5]
        if got.get("kind"):
            cache_put(ck, got)
    return got


def main():
    apply = "--apply" in sys.argv
    traces_first = "--traces-first" in sys.argv
    tn = {norm(os.path.basename(p)) for p in glob.glob(f"{CR}/*") if os.path.isdir(p)}

    todo = []
    for f in sorted(glob.glob(f"{AUD}/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not d.get("needs_web_confirmation"):
            continue
        nb = norm(d["benchmark"])
        tr = any(t.startswith(nb[:18]) or nb.startswith(t[:18]) for t in tn)
        if traces_first and not tr:
            continue
        todo.append((f, d, tr))
    print(f"{len(todo)} records the pipeline itself marked as needing a web check "
          f"({sum(1 for _, _, t in todo if t)} of them have agent traces already run)")
    if todo:
        config.require_endpoint(); config.api_key()

    out = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(confirm, d): (f, d, tr) for f, d, tr in todo}
        for fu in as_completed(futs):
            f, d, tr = futs[fu]
            try:
                o = fu.result()
            except Exception as e:
                print(f"  err {type(e).__name__}"); continue
            if not o:
                continue
            out.append((f, d, tr, o))

    from collections import Counter
    print("\n" + "=" * 74)
    print(dict(Counter(o.get("kind") for _, _, _, o in out)))
    for f, d, tr, o in sorted(out, key=lambda x: (x[3].get("kind") or "", x[1]["benchmark"])):
        mark = "*" if tr else " "
        agree = ("agrees with candidate [%d]" % o["matches_candidate"]
                 if o.get("matches_candidate") is not None else "web only, no candidate matched")
        print(f"\n{mark}{d['benchmark'][:58]}")
        print(f"    {o.get('kind')} · conf {o.get('confidence')} · {agree}")
        if o.get("title"):
            print(f"    -> {str(o['title'])[:78]}  {o.get('arxiv') or ''}")
        print(f"    {str(o.get('why'))[:110]}")
        if apply:
            d["web_identity"] = {k: o.get(k) for k in
                                 ("kind", "title", "arxiv", "matches_candidate", "confidence", "why")}
            d["web_identity"]["rule_version"] = IDENT_VERSION
            # The flag is only cleared when a paper was actually found. A shared task with no
            # defining paper keeps the flag and gains the reason -- the record should say which of
            # the two it is, not go quiet.
            if o.get("kind") == "paper" and (o.get("title") or o.get("arxiv")):
                d["identity_resolvable"] = True
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
    print(f"\n{'written' if apply else 'dry run; pass --apply to write'}")
    print("A record whose identity is now known can be extracted; one that has no defining paper "
          "cannot,\nand saying which is which is the point -- both were `no_defining_paper` before.")


if __name__ == "__main__":
    main()
