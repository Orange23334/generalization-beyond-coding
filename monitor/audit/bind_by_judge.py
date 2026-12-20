#!/usr/bin/env python3
"""When the quote names the benchmark but nothing places the number, ask -- and demand the quote.

Two cheaper checks run first and settle most of it. `binding_colocated` catches a sentence sitting
beside its number, and `bind_by_table` catches a number sitting under a column, row group or caption
that names the benchmark. What is left are rows where the paper plainly says it evaluated on this
benchmark, the number is real and verified, and nothing mechanical connects the two.

That connection is a judgment about a paper, so it is judged. Two constraints keep it checkable:
the answer must QUOTE the fragment it turns on, and a bound verdict must say WHICH of the paper's
statements does the binding. An unquoted yes is the same guess by a longer route.

The judge is told to refuse rather than reach. A paper that evaluates on six benchmarks and reports
one table per benchmark binds each number; a paper that reports an average over six binds none of
them to any single one, and saying so is the right answer.

    python bind_by_judge.py --estimate
    python bind_by_judge.py --apply
"""
import os, re, sys, json, glob, time, hashlib, threading, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
D = config.D
VERSION = "bj1"
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_lk = threading.Lock(); usage = [0, 0]; _gk = [0]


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


def llm(prompt, maxtok=350):
    last = None
    for a in range(4):
        with _lk: k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=70,
                                   messages=[{"role": "user", "content": prompt}], max_tokens=maxtok)
            with _lk: usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = e; time.sleep(min(2 ** a, 15))
    raise RuntimeError(str(last)[:80])


def jparse(t):
    m = re.search(r"\{.*\}", str(t or ""), re.S)
    if not m: return None
    try: return json.loads(m.group())
    except Exception: return None


P = """Does this paper report this number ON this benchmark?

  benchmark: {bench}{aliases}
  method:    {method}
  score:     {score}  ({metric})

  the sentence that names the benchmark:
    {bq}

  where the number sits in its table:
    caption:  {cap}
    column:   {col}
    row group:{grp}

  the sentence containing the number:
    {sq}

The sentence naming the benchmark and the number are in different places, which is normal -- papers
put what they evaluated on in prose and the numbers in a table. The question is whether the paper,
taken together, reports THIS number on THIS benchmark.

Say no when the paper does not settle it. In particular:
  - a number that is an AVERAGE across several benchmarks is not this benchmark's number
  - a table covering several benchmarks binds a number only through its own column or row
  - a paper that merely CITES this benchmark, without evaluating on it, binds nothing

Reply with JSON only:
{{"bound": true|false,
  "why": "<the fragment you decided on, quoted from the text above>"}}"""


def judge(d, r):
    al = [x for x in (d.get("aliases") or []) if x][:4]
    cell = r.get("score_cell") or {}
    ck = _ck("bindjudge", VERSION, d["benchmark"], str(r.get("method")), str(r.get("score")),
             str(r.get("benchmark_binding_quote"))[:200])
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(
                bench=d["benchmark"][:90],
                aliases=f"  (also called: {', '.join(al)})" if al else "",
                method=str(r.get("method"))[:60], score=str(r.get("score"))[:40],
                metric=str(r.get("metric"))[:50],
                bq=str(r.get("benchmark_binding_quote"))[:420],
                cap=str(cell.get("caption"))[:150], col=str(r.get("score_column"))[:60],
                grp=str(r.get("row_group"))[:60],
                sq=str(r.get("score_evidence_quote"))[:280])))
        except Exception:
            return None
        if isinstance(got, dict) and "bound" in got:
            cache_put(ck, got)
        else:
            return None
    return got


def main():
    apply = "--apply" in sys.argv
    jobs = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        for r in d.get("leaderboard") or []:
            if r.get("benchmark_binding_verified") is not False: continue
            if r.get("from_defining_paper"): continue
            if not r.get("binding_quote_names_benchmark"): continue
            jobs.append((f, d, r))
    n = len(jobs)
    print(f"{n} rows: quote names the benchmark, nothing mechanical places the number")
    print(f"estimate ${n*700/1e6*0.75 + n*90/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return

    # Stop here when no endpoint or key is configured: inside the worker threads a failed call is
    # caught and counted as "unjudged".
    config.require_endpoint()
    config.api_key()

    stat = collections.Counter(); files = {}; ex = []
    with ThreadPoolExecutor(max_workers=10) as ex_:
        futs = {ex_.submit(judge, d, r): (f, d, r) for f, d, r in jobs}
        for fu in as_completed(futs):
            f, d, r = futs[fu]
            try: o = fu.result()
            except Exception: o = None
            if not o:
                stat["unjudged"] += 1; continue
            # The prompt demands the reason be quoted; this enforces it. A `why` that does not
            # name the benchmark cannot be checked by a reader: it may quote a table row about
            # another benchmark, name a subset, or paraphrase the question back. A constraint
            # written into a prompt and not enforced in code is a suggestion.
            why = re.sub(r"[^a-z0-9]", "", str(o.get("why") or "").lower())
            keys = [re.sub(r"[^a-z0-9]", "", str(x).lower())
                    for x in [d["benchmark"], d["benchmark"].split("(")[0]] + (d.get("aliases") or [])]
            keys = [k for k in keys if len(k) >= 4]
            if o.get("bound") and not any(k in why for k in keys):
                r["binding_judge_why"] = str(o.get("why") or "")[:220]
                r["binding_judge_rejected"] = "the reason given does not name this benchmark"
                stat["bound but the reason does not name it -- refused"] += 1
                files[f] = d
                continue
            if o.get("bound"):
                r["benchmark_binding_verified"] = True
                r["binding_established_by"] = "judged_from_paper"
                r["binding_judge_why"] = str(o.get("why") or "")[:220]
                stat["bound"] += 1; files[f] = d
                if len(ex) < 6:
                    ex.append((d["benchmark"][:22], str(r.get("method"))[:18],
                               str(o.get("why"))[:70]))
            else:
                r["binding_judge_why"] = str(o.get("why") or "")[:220]
                stat["still unbound"] += 1; files[f] = d

    for k, v in stat.most_common(): print(f"   {v:5}  {k}")
    print("\nbound, with the fragment it turned on:")
    for b, m, w in ex: print(f"   {b:24}{m:20}{w}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["binding_judge_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")
    print(f"tokens in/out {usage[0]}/{usage[1]} | ${usage[0]/1e6*0.75 + usage[1]/1e6*4.5:.2f}")


if __name__ == "__main__":
    main()
