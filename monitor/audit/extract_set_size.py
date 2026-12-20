#!/usr/bin/env python3
"""How many tasks does this benchmark actually have? Ask its defining paper.

Coverage -- what fraction of a benchmark a run covered -- is the number that decides whether a
result means anything, and it needs the size of the benchmark. Where no run policy records that
size, the only number available is the run plan's own cap, and reporting the cap as the full set
turns "we ran 20 tasks" into "we covered 100% of the benchmark".

The benchmark's own paper states its size, and we already hold the full text. So the question is
asked there, with the same rule the rest of the audit uses: an answer must come with the sentence
it came from, and the sentence must be in the paper.

Sizes are not one number. A benchmark has a test split, sometimes a dev split, often subsets or
tracks, and the useful figure is the one an evaluation would run against. All of them are recorded
with what they count, because a coverage figure against the wrong denominator is worse than none.

    python extract_set_size.py --estimate
    python extract_set_size.py --apply

Only benchmarks that have runs of the coding agent under `<data root>/compare_results/<benchmark>/`
(a file `inst_0000.json`) and no `<data root>/t1_specs/<benchmark>/run_policy.json` are asked
about. In a data root without those folders the script finds no benchmark and writes nothing.
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fulltext_lib import fulltext                                        # noqa: E402
from _audit_t1_v3 import quote_in                                        # noqa: E402

D = config.D
CR = f"{D}/compare_results"
SIZE_VERSION = "sz1"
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


def llm(prompt, maxtok=600):
    last = None
    for a in range(5):
        with _lk: k = config.api_key(_gk[0]); _gk[0] += 1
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


P = """How many tasks does the benchmark "{bench}" contain? Answer from its own paper.

{body}

A benchmark usually reports several counts -- a total, a test split, a dev split, per-domain or
per-track subsets. Record each one you can support with a sentence from the text above, and say
what each counts.

Then name the one an evaluation of this benchmark would be run against: normally the test split,
or the total when the benchmark has no split. That is the denominator a coverage figure needs, and
choosing the wrong one makes a partial run look complete or a complete run look partial.

Every count must carry the sentence it came from, copied exactly. A count you cannot quote is a
count you should not report.

Reply with JSON only:
{{"counts": [{{"n": <integer>, "what": "<what this counts>", "quote": "<exact sentence>"}}],
  "evaluation_n": <integer> or null,
  "evaluation_what": "<what that number counts>",
  "why": "<one sentence: why that is the set an evaluation runs against>"}}"""


def size_of(bench, arxiv, body):
    ck = _ck("setsize", SIZE_VERSION, bench, str(arxiv))
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(bench=bench[:110], body=body[:14000]))) or {}
        except Exception:
            return None
        if "counts" in got or "evaluation_n" in got:
            cache_put(ck, got)
    return got


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


def main():
    apply = "--apply" in sys.argv
    have = {s for s in os.listdir(f"{D}/t1_specs")
            if os.path.exists(f"{D}/t1_specs/{s}/run_policy.json")} \
        if os.path.isdir(f"{D}/t1_specs") else set()
    slugs = {os.path.basename(os.path.dirname(p))
             for p in glob.glob(f"{CR}/*/inst_0000.json")} - have

    jobs = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not d.get("arxiv"):
            continue
        nb = norm(d.get("benchmark", ""))
        if not any(norm(s).startswith(nb[:18]) or nb.startswith(norm(s)[:18]) for s in slugs):
            continue
        jobs.append((f, d))
    print(f"{len(jobs)} benchmarks that have runs but no established set size")
    print(f"estimate ${len(jobs)*4200/1e6*0.75 + len(jobs)*300/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return
    if jobs:
        config.require_endpoint(); config.api_key()

    from collections import Counter
    stat = Counter(); shown = []; files = {}

    def one(job):
        f, d = job
        b = fulltext(d["arxiv"]) or ""
        if not b:
            return (f, d, None, "")
        return (f, d, size_of(d["benchmark"], d["arxiv"], b), b)

    with ThreadPoolExecutor(max_workers=10) as ex:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            try:
                f, d, o, b = fu.result()
            except Exception:
                stat["error"] += 1; continue
            if not o:
                stat["no_fulltext_or_answer"] += 1; continue
            keep = []
            for c in (o.get("counts") or []):
                if not isinstance(c, dict) or not c.get("quote"):
                    continue
                if b and not quote_in(c["quote"], b):
                    stat["count_quote_not_in_paper"] += 1
                    continue
                keep.append(c)
            n = o.get("evaluation_n")
            # The headline number must itself be one of the quoted counts. A number that survives
            # only in the summary field is a number nothing supports.
            if n is not None and not any(str(c.get("n")) == str(n) for c in keep):
                stat["headline_unsupported"] += 1
                n = None
            d["set_size"] = {"counts": keep, "evaluation_n": n,
                             "evaluation_what": o.get("evaluation_what"),
                             "why": o.get("why"), "version": SIZE_VERSION,
                             "source": "defining paper"}
            stat["with_size" if n else "no_supported_size"] += 1
            if n and len(shown) < 14:
                shown.append((d["benchmark"][:34], n, str(o.get("evaluation_what"))[:30]))
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:28} {v}")
    print()
    for x in shown:
        print(f"   {x[0]:36}{x[1]:>8}  {x[2]}")
    cost = usage[0] / 1e6 * 0.75 + usage[1] / 1e6 * 4.5
    print(f"\ntokens in/out {usage[0]}/{usage[1]} | ${cost:.2f}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["set_size_version"] = SIZE_VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"written to {len(files)} records")
    else:
        print("dry run; pass --apply to write")


if __name__ == "__main__":
    main()
