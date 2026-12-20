#!/usr/bin/env python3
"""Semantic attribution check for EVERY leaderboard row.

The mechanical gate proves a number EXISTS in the paper. It cannot prove the number belongs
to THIS method on THIS benchmark. That is a semantic judgment, so it is an LLM call - for
every row, not a sampled or pre-filtered subset.

Why no cheap pre-filter: a number that belongs to a different table row is numerically
plausible, so any range or format screen would pass it. Filtering first would systematically
miss exactly the cases this layer exists to catch.

Each row is checked against its evidence quote plus the surrounding source context, and the
model must return one verdict:
  ok | wrong_method | wrong_benchmark | wrong_metric | not_a_score | unclear

Writes attribution fields back onto the rows. Touches nothing else.
"""
import os
import json, re, os, glob, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from fulltext_lib import fulltext, source_of
import litellm
import config
litellm.drop_params = True

D = config.D
AUD, FT = f"{D}/_v3_audit", f"{D}/_p2_fulltext"
ATTR_VERSION = "attr2"  # part of the cache key; attr2 judges against LaTeX full text, attr1 judged against PDF text
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
LLMW = 10
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]

def _ck(*p):
    import hashlib
    return hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]
def cache_get(k):
    f = f"{LLMC}/{k}.json"
    if os.path.exists(f):
        try: return json.load(open(f))
        except Exception: return None
    return None
def cache_put(k, v):
    try: json.dump(v, open(f"{LLMC}/{k}.json", 'w'), ensure_ascii=False)
    except Exception: pass

def llm(p, maxtok=500):
    last = None
    for a in range(5):
        with _lk: k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": p}], max_tokens=maxtok)
            with _lk: usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e); time.sleep(min(2 ** a, 20))
    raise RuntimeError(last[:80])

def jparse(s):
    m = re.search(r'\{.*\}', s or "", re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None

def context_around(body, quote, width=1800):
    """Mechanical: widen the window around the quote so the model can see the table header
    and neighbouring rows - that is what reveals misattribution."""
    if not body or not quote: return quote or ""
    key = re.sub(r'\s+', ' ', quote)[:60]
    norm = re.sub(r'\s+', ' ', body)
    i = norm.find(key)
    if i < 0:
        toks = [t for t in key.split() if len(t) > 3][:3]
        for t in toks:
            i = norm.find(t)
            if i >= 0: break
    if i < 0: return quote
    return norm[max(0, i - width): i + width]

P = """Benchmark under audit: "{bench}"   (aliases: {aliases})

A leaderboard row was extracted from a paper. Decide whether the number really belongs to
THIS method on THIS benchmark. Misattribution is common: a number may be real but belong to a
different table row, a different backbone, a different dataset column, or a different metric.

CLAIMED ROW
  method   : {method}
  backbone : {backbone}
  score    : {score}
  metric   : {metric}

EVIDENCE QUOTE the extractor used:
  {quote}

SURROUNDING CONTEXT from the paper (table header / neighbouring rows may appear here):
{ctx}

Verdicts:
  ok             - the number is this method's result on this benchmark
  wrong_method   - the number belongs to a different method/system/baseline
  wrong_benchmark- the number is for a different dataset/benchmark
  wrong_metric   - the number is a different quantity than the stated metric
  not_a_score    - not a result at all (a citation, a count, a hyperparameter, a fragment)
  unclear        - the context is insufficient to tell

Also judge whether `method` names a real system, or is merely a sentence fragment.

Return ONLY JSON:
{{"verdict": "ok|wrong_method|wrong_benchmark|wrong_metric|not_a_score|unclear",
  "method_name_is_real_system": bool,
  "belongs_to": string|null,        // if wrong_method: whose number is it
  "corrected_score": string|null,   // if you can read this method's true score here
  "note": string, "confidence": number}}"""

def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    jobs = []
    for f in sorted(glob.glob(f'{AUD}/*.json')):
        d = json.load(open(f))
        if d.get('flag'): continue
        if only and only.lower() not in d['benchmark'].lower(): continue
        for i, r in enumerate(d.get('leaderboard', [])):
            if r.get('score'): jobs.append((f, d, i))
    print(f"attribution check on {len(jobs)} leaderboard rows (all of them)", flush=True)

    files = {}
    def do(job):
        f, d, i = job
        r = d['leaderboard'][i]
        ax = r.get('arxiv')
        body = (fulltext(ax) or "") if ax else ""   # shared channel: LaTeX -> PDF -> ar5iv
        quote = r.get('score_evidence_quote') or ""
        ctx = context_around(body, quote)
        # The quote and the excerpt ARE the question, so they are part of the cache key. A key
        # has to name every input that reaches the model: the full text changes (for example when
        # the paper's own macros are expanded), and an answer computed from other text must not
        # be served for it.
        ck = _ck("attr", ATTR_VERSION, MINI, d['benchmark'], r.get('method'), r.get('score'),
                 _ck(quote[:900], ctx[:3500]))
        o = cache_get(ck)
        if o is None:
            o = jparse(llm(P.format(bench=d['benchmark'], aliases=", ".join((d.get('aliases') or [])[:5]),
                                    method=r.get('method'), backbone=r.get('backbone'),
                                    score=r.get('score'), metric=r.get('metric'),
                                    quote=quote[:900], ctx=ctx[:3500]))) or {}
            # Never freeze a failed parse: an empty object reads downstream as "attribution reached
            # no verdict", which is not what unparseable JSON means.
            if o:
                cache_put(ck, o)
        return (f, i, o)

    config.require_endpoint()
    config.api_key()
    results = []
    with ThreadPoolExecutor(max_workers=LLMW) as ex:
        for fu in as_completed([ex.submit(do, j) for j in jobs]):
            try: results.append(fu.result())
            except Exception as e: print("  err", str(e)[:60], flush=True)

    # write back
    for f, i, o in results:
        if f not in files: files[f] = json.load(open(f))
        row = files[f]['leaderboard'][i]
        row['attribution_verdict'] = o.get('verdict')
        row['attribution_ok'] = (o.get('verdict') == 'ok')
        row['attribution_note'] = o.get('note')
        row['attribution_belongs_to'] = o.get('belongs_to')
        # This stage judges a row from its quote and the text around it. A row review that read
        # the whole paper and found that the method label is not a system is the better evidence
        # about what the row is; a verdict from a 900-character excerpt does not overturn it.
        rev = row.get('comparator_review') or {}
        if str(rev.get('problem', '')).lower().startswith(('method is not', 'method name is not',
                                                           'method label is not')):
            row['method_name_is_real_system'] = False
        else:
            row['method_name_is_real_system'] = o.get('method_name_is_real_system')
        if o.get('corrected_score'): row['attribution_corrected_score'] = o['corrected_score']
    for f, d in files.items():
        d.setdefault('provenance', {})['attribution_version'] = ATTR_VERSION
        json.dump(d, open(f, 'w'), ensure_ascii=False, indent=1)

    from collections import Counter
    c = Counter(o.get('verdict') for _, _, o in results)
    frag = sum(1 for _, _, o in results if o.get('method_name_is_real_system') is False)
    cost = usage[0]/1e6*0.25 + usage[1]/1e6*2.0
    print(f"\n=== attribution: {len(results)} rows | ${cost:.2f} ===")
    print(f"  {dict(c)}")
    print(f"  method name is not a real system: {frag}")

if __name__ == "__main__": main()
