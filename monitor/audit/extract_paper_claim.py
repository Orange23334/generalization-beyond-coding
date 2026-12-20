#!/usr/bin/env python3
"""For a row measured on the paper's own ruler, record what the paper says it wins at.

Some clean rows are not on their benchmark's axis: they report a metric the benchmark does not use,
or a composite the paper defines itself, or their column is in dispute. Their numbers are real and
they are not comparable, so a leaderboard can do one of two things with them -- hide them, or show
them with enough context that a reader can judge. Hiding them loses the most interesting rows,
because a paper that changes the measure usually does so because it is claiming something the old
measure could not show.

So the paper is asked what it claims, in its own words, and the answer is stored as a CLAIM.

That word is the whole point of this stage. Everything else in a record is evidence that survived a
check: a quote located in the source, a number found in a table, a repository that exists. A claim
survived nothing -- it is the authors asserting that their system is better, which is what every
paper asserts. It is worth recording because it tells a reader what the paper thought it was
demonstrating, and it is worth labelling because such a sentence reads exactly like a finding when
it sits next to one.

The renderer must therefore never put a claim in the same band as a score, and the field is named
so that a reader cannot mistake it: `paper_claim`, with `claim_quote`, and no `verified` sibling,
because there is nothing here to verify.

    python extract_paper_claim.py --estimate
    python extract_paper_claim.py --apply
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fulltext_lib import fulltext                                        # noqa: E402
from render_leaderboard import status, metric_key                        # noqa: E402
from _audit_t1_v3 import quote_in                                        # noqa: E402

D = config.D
CLAIM_VERSION = "cl1"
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


P = """This paper reports a result on the benchmark "{bench}" using a measure the benchmark itself
does not use: it reports {metric} where {bench} is scored on {primary}.

  the system:  {method}
  its number:  {score}
  other numbers on the same row: {others}

Below is the paper's text. What does the paper claim it does better, and on what?

  paper: {title}

{body}

Answer with the paper's OWN sentence -- copied exactly, not paraphrased. A claim is a statement
that this system is better, or achieves something, at some specific thing. "We propose X" is not a
claim of superiority; "X outperforms Y by 12 points on Z" is.

Also say, in your own words, WHY the paper is not using the benchmark's usual measure, if the paper
says: a new capability the old measure cannot see, a different task built from the same data, a
cheaper proxy, or it does not say.

Reply with JSON only:
{{"claim_quote": "<the paper's exact sentence>" or null,
  "claims_to_beat": "<what it says it beats, as the paper names it>" or null,
  "on_what": "<the measure or aspect the claim is about>" or null,
  "why_different_measure": "<one sentence, or 'the paper does not say'>"}}"""


def claim_for(ax, bench, primary, r, title, body):
    ck = _ck("paperclaim", CLAIM_VERSION, ax, bench, str(r.get("method")))
    got = cache_get(ck)
    if got is None:
        others = ", ".join(f"{x.get('header')}={x.get('value')}"
                           for x in (r.get("other_metrics") or [])[:8]) or "-"
        try:
            got = jparse(llm(P.format(bench=bench[:70], metric=str(r.get("metric"))[:50],
                                      primary=str(primary)[:40], method=str(r.get("method"))[:40],
                                      score=str(r.get("score"))[:24], others=others[:200],
                                      title=str(title)[:150], body=body[:9000]))) or {}
        except Exception:
            return None
        if "claim_quote" in got:
            cache_put(ck, got)
    return got


def primary_metric(d):
    from collections import Counter
    c = Counter()
    for r in (d.get("leaderboard") or []):
        if (r.get("defining_paper_baseline") or r.get("from_defining_paper")) and r.get("metric"):
            c[metric_key(r)] += 1
    if not c:
        for r in (d.get("leaderboard") or []):
            if r.get("metric"):
                c[metric_key(r)] += 1
    return c.most_common(1)[0][0] if c else None


def main():
    apply = "--apply" in sys.argv
    jobs = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        pm = primary_metric(d)
        for r in (d.get("leaderboard") or []):
            if not r.get("score") or r.get("defining_paper_baseline") or not r.get("arxiv"):
                continue
            if status(r)[0] != "clean":
                continue
            off = (r.get("on_benchmark_axis") is False or bool(r.get("paper_defined_metrics"))
                   or bool(r.get("column_disagreement"))
                   or (pm and metric_key(r) != pm and r.get("on_benchmark_axis") is None))
            if off:
                jobs.append((f, d, r, pm))
    n = len(jobs)
    print(f"{n} rows measured off this benchmark's axis")
    print(f"estimate ${n*3000/1e6*0.75 + n*260/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return
    config.require_endpoint()
    config.api_key()

    bodies, files = {}, {}
    from collections import Counter
    stat = Counter(); shown = []

    def one(job):
        f, d, r, pm = job
        ax = r["arxiv"]
        with _lk:
            b = bodies.get(ax)
        if b is None:
            b = fulltext(ax) or ""
            with _lk:
                bodies[ax] = b
        if not b:
            return (f, d, r, None, "")
        return (f, d, r, claim_for(ax, d["benchmark"], pm, r, r.get("paper"), b), b)

    with ThreadPoolExecutor(max_workers=10) as ex:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            try:
                f, d, r, o, b = fu.result()
            except Exception:
                stat["error"] += 1; continue
            if not o:
                stat["no_answer"] += 1; continue
            q = o.get("claim_quote")
            # A claim is still a quote, and a quote that is not in the paper is an invention --
            # the one thing about a claim that CAN be checked, so it is.
            if q and b and not quote_in(q, b):
                stat["claim_quote_not_in_paper"] += 1
                o["claim_quote_rejected"] = q
                o["claim_quote"] = None
            r["paper_claim"] = {k: o.get(k) for k in
                                ("claim_quote", "claims_to_beat", "on_what",
                                 "why_different_measure", "claim_quote_rejected")}
            r["paper_claim"]["version"] = CLAIM_VERSION
            stat["with_claim" if o.get("claim_quote") else "no_claim_found"] += 1
            if o.get("claim_quote") and len(shown) < 10:
                shown.append((d["benchmark"][:22], str(r.get("method"))[:18],
                              str(o.get("on_what"))[:24], str(o.get("claim_quote"))[:76]))
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:26} {v}")
    print()
    for x in shown:
        print(f"  {x[0]:24}{x[1]:20}[{x[2]:24}] {x[3]}")
    cost = usage[0] / 1e6 * 0.75 + usage[1] / 1e6 * 4.5
    print(f"\ntokens in/out {usage[0]}/{usage[1]} | ${cost:.2f}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["paper_claim_version"] = CLAIM_VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"written to {len(files)} records. These are CLAIMS, not results: the renderer must "
              f"keep them\nout of any band that ranks numbers.")
    else:
        print("dry run; pass --apply to write")


if __name__ == "__main__":
    main()
