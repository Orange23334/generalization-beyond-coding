#!/usr/bin/env python3
"""Give a name to the rows whose method field is not a name.

The attribution pass answers, per row, whether the string in `method` is a system's name. Rows
fail that check in four different ways:

    \\methodname{}  {\\tool}          a LaTeX macro the extractor never resolved
    "method"  "$$-Play"  "lmtt DMoA"  a macro the expander DID resolve, into rubbish -- and rubbish
                                      that looks like a name, which is worse than leaving it
    None                              no name extracted at all
    "our framework"  "the pipeline"   the paper refers to its own system and never names it here

A row that cannot be named cannot be looked up, so it can never be given a repository, so it can
never become a usable candidate however good its number is. The rows judged multi-agent are the
ones where that costs something.

The name is not guessed. Every one of these rows belongs to a paper, and a paper that proposes a
system almost always names it in its own title or abstract. So the question put to the model is
narrow and checkable: what does THIS paper call the system it proposes? -- and the answer is
rejected unless it occurs in the title or the abstract. `method_raw` keeps the original string, so
the substitution is auditable rather than silent, and a paper that names nothing keeps its row
unnamed rather than acquiring an invention.

    python resolve_self_named_methods.py            # show
    python resolve_self_named_methods.py --apply
    python resolve_self_named_methods.py --multi-agent-only --apply
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm

litellm.drop_params = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fulltext_lib import fulltext                                        # noqa: E402
import config                                                            # noqa: E402

D = config.D
NAME_VERSION = "n1"
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]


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


def llm(prompt, maxtok=500):
    last = None
    for a in range(5):
        with _lk: k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": prompt}], max_tokens=maxtok)
            with _lk: usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e); time.sleep(min(2 ** a, 20))
    raise RuntimeError(str(last)[:80])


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


P = """This row was extracted from the paper below, reporting a score on the benchmark "{bench}":

    method field: {method}
    score:        {score}
    quote:        {quote}

The method field is not a system's name -- it is a LaTeX macro, a mis-expanded macro, an empty
value, or a phrase like "our framework" that refers to a system without naming it.

Paper title:    {title}

Abstract:
{abstract}

What does this paper call the system this row is about? Answer ONLY with a name that literally
appears in the title or the abstract above -- that is the check that keeps this from becoming a
guess. A paper that proposes a system nearly always names it there.

Answer null if:
  - the paper names no system (many benchmark papers only report baselines), or
  - the row is not about the paper's own system -- "Random Guess", "Human Performance" and
    "GPT-4 zero-shot" are settings and models, not systems this paper built and named, or
  - you would have to take the name from anywhere other than the title or abstract.

Reply with JSON only:
{{"name": "<the system's name>" or null,
  "found_in": "title" | "abstract" | null,
  "why": "<one short sentence>"}}"""


def resolve(bench, row, title, abstract):
    ck = _ck("selfname", NAME_VERSION, bench, str(row.get("method")),
             str(row.get("arxiv")), str(row.get("score")))
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(bench=bench, method=row.get("method"),
                                      score=row.get("score"),
                                      quote=str(row.get("score_evidence_quote"))[:300],
                                      title=title[:300], abstract=abstract[:2500]))) or {}
        except Exception:
            return None
        if "name" in got:
            cache_put(ck, got)
    name = str(got.get("name") or "").strip()
    if not name:
        return got
    # The check that makes this a lookup rather than a guess.
    hay = norm(title) + norm(abstract)
    if norm(name) not in hay:
        got["rejected"] = "the name does not occur in the title or abstract"
        got["name"] = None
    return got


def head_of(arxiv):
    """Title and abstract from the same full-text channel the rows were extracted from."""
    body = fulltext(arxiv) or ""
    if not body:
        return "", ""
    t = re.search(r'\\title\{(.{4,200}?)\}', body, re.S)
    title = re.sub(r'\s+', ' ', t.group(1)) if t else re.sub(r'\s+', ' ', body[:200])
    a = re.search(r'\\begin\{abstract\}(.{40,4000}?)\\end\{abstract\}', body, re.S)
    abstract = re.sub(r'\s+', ' ', a.group(1)) if a else re.sub(r'\s+', ' ', body[:2500])
    return re.sub(r'\\[a-zA-Z]+\{?|\}', '', title), re.sub(r'\\[a-zA-Z]+\{?|\}', '', abstract)


def resolve_record(f, d, apply=False, ma_only=True, verbose=True):
    """Name this record's unnamed rows. One record, callable by the orchestrator.

    Runs AFTER extraction, because extraction rebuilds `method` from the paper and would put the
    macro back; and BEFORE the repository stage, because a row renamed here needs its repository
    looked up under the new name -- the old verdict was found for a string that is now gone.
    """
    jobs = []
    for i, r in enumerate(d.get("leaderboard") or []):
        if r.get("method_name_is_real_system") is not False:
            continue
        if ma_only and (r.get("method_type_verified") or r.get("method_type")) != "multi_agent":
            continue
        if not r.get("arxiv"):
            continue
        jobs.append((i, r))
    if not jobs:
        return 0
    heads, named = {}, 0
    for i, r in jobs:
        ax = r["arxiv"]
        if ax not in heads:
            heads[ax] = head_of(ax)
        title, abstract = heads[ax]
        if not title and not abstract:
            continue
        o = resolve(d["benchmark"], r, title, abstract) or {}
        if not o.get("name"):
            continue
        row = d["leaderboard"][i]
        row.setdefault("method_raw", row.get("method"))
        row["method"] = o["name"]
        row["method_name_resolved_from"] = o.get("found_in")
        row["method_name_resolved_why"] = o.get("why")
        # The repository verdict and the attribution pass's real-system flag were found for the
        # OLD string. They are not evidence about the new one, so both are reset; the other
        # fields of that pass (attribution_*) stay.
        row["method_name_is_real_system"] = None
        for k in ("repro_repo_verdict", "repro_repo_url", "repro_repo_why"):
            row.pop(k, None)
        named += 1
        verbose and print(f"    {str(r.get('method_raw') or r.get('method'))[:26]:28} -> "
                          f"{o['name'][:30]} ({o.get('found_in')})")
    if named and apply:
        d.setdefault("provenance", {})["self_name_version"] = NAME_VERSION
        json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
    return named


def main():
    apply = "--apply" in sys.argv
    ma_only = "--multi-agent-only" in sys.argv
    jobs = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        # Only the records of the current extractor version. Rows in older records are
        # re-extracted by an extractor that resolves macros, so naming them here buys nothing.
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        for i, r in enumerate(d.get("leaderboard") or []):
            if r.get("method_name_is_real_system") is not False:
                continue
            if ma_only and (r.get("method_type_verified") or r.get("method_type")) != "multi_agent":
                continue
            if not r.get("arxiv"):
                continue
            jobs.append((f, d["benchmark"], i, r))
    print(f"{len(jobs)} unnamed rows to resolve")

    heads, out = {}, []

    def one(job):
        f, bench, i, r = job
        ax = r["arxiv"]
        with _lk:
            h = heads.get(ax)
        if h is None:
            h = head_of(ax)
            with _lk:
                heads[ax] = h
        if not h[0] and not h[1]:
            return (f, i, r, {"name": None, "why": "no full text for this paper"})
        return (f, i, r, resolve(bench, r, h[0], h[1]) or {"name": None, "why": "call failed"})

    # Stop here when no endpoint or key is configured: inside the worker threads a failed call is
    # caught and reported as "call failed".
    config.require_endpoint()
    config.api_key()

    with ThreadPoolExecutor(max_workers=8) as ex:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            try:
                out.append(fu.result())
            except Exception as e:
                print(f"  err {type(e).__name__} {str(e)[:60]}")

    named = [x for x in out if (x[3] or {}).get("name")]
    files = {}
    for f, i, r, o in named:
        if f not in files:
            files[f] = json.load(open(f))
        row = files[f]["leaderboard"][i]
        row.setdefault("method_raw", row.get("method"))
        row["method"] = o["name"]
        row["method_name_resolved_from"] = o.get("found_in")
        row["method_name_resolved_why"] = o.get("why")
        # The repository verdict and the attribution pass's real-system flag were found for the
        # OLD string. They are not evidence about the new one, so both are reset; the other
        # fields of that pass (attribution_*) stay.
        row["method_name_is_real_system"] = None
        row.pop("repro_repo_verdict", None)
        row.pop("repro_repo_url", None)
        row.pop("repro_repo_why", None)
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["self_name_version"] = NAME_VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)

    for f, i, r, o in sorted(named, key=lambda x: x[3].get("found_in") or ""):
        t = (r.get("method_type_verified") or r.get("method_type") or "?")
        print(f"  {t:12}{str(r.get('method'))[:30]:32} -> {o['name'][:28]:30} "
              f"({o.get('found_in')}) {str(r.get('score'))[:10]}")
    rej = [x for x in out if (x[3] or {}).get("rejected")]
    print(f"\n{len(named)} named | {len(rej)} rejected because the name was not in the title or "
          f"abstract | {len(out) - len(named) - len(rej)} left unnamed")
    print(f"tokens in/out {usage[0]}/{usage[1]}")
    print("Rows that were renamed lost their repository verdict: it was found for the old string, "
          "and\nre-deriving it is the repo stage's job, not this one's.")
    print(f"{'written' if apply else 'dry run; pass --apply to write'}")


if __name__ == "__main__":
    main()
