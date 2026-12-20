#!/usr/bin/env python3
"""Source-record consistency check.

Runs AFTER identity resolution and BEFORE the citer sweep. It asks one question:

    does the benchmark entry in our source data actually describe the paper we resolved?

Some entries in `_website_data.json` are simply wrong: they were written during collection
and never validated. Sweeping such an entry spends the whole budget for it and produces
nothing.

  Example: an entry that describes a kinase-compound activity dataset as a benchmark "introduced
  by" an agent paper that never mentions kinases. The entry conflates an assay with an unrelated
  paper, and every citing paper would be swept for no rows.

Entries judged inconsistent are put on a HUMAN REVIEW QUEUE (`_source_record_review.json`).
They are NOT skipped: no reliable threshold exists for this judgement, and a false positive
would silently drop a good benchmark.
"""
import os
import json, re, os, glob, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from fulltext_lib import fulltext, source_of
import litellm
litellm.drop_params = True
import config

# The data root, the endpoint, the model name and the keys are decided in config.py.
D = config.D
AUD, FT, LLMC = f"{D}/_v3_audit", f"{D}/_p2_fulltext", f"{D}/_llm_cache"
SRC_VERSION = "src2"  # src2: variant-aware. A stricter prompt misses true positives, so the
                      # output is treated as a HUMAN REVIEW QUEUE rather than an automatic skip.
GW = config.api_keys()
BASE = config.BASE; STRONG = config.MODEL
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

def llm(p, maxtok=600):
    last = None
    for a in range(5):
        with _lk: k = config.api_key(_gk[0]); _gk[0] += 1
        try:
            r = litellm.completion(model=STRONG, api_key=k, api_base=BASE, timeout=120,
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

P = """A benchmark entry from our audit database, and the paper we resolved as its defining paper.

ENTRY (as written by whoever collected it):
  name        : {bench}
  domain      : {domain}
  recorded SOTA: {sota}
  curated link : {paper}

RESOLVED PAPER:
  title   : {title}
  abstract: {abstract}

VARIANT CONTEXT (already established by the variant stage):
  is_variant : {is_variant}
  parent     : {parent}
  the resolved paper defines: {defines}

Is the ENTRY a faithful description of a benchmark that this PAPER defines or evaluates on?

Entries are sometimes wrong: a collector may conflate a dataset with an unrelated paper, name
a benchmark the paper never uses, or describe a task the paper does not perform. Check that
the datasets/tasks named in the entry actually appear in the paper.

CRITICAL: if is_variant is true, then "the entry names a subset/track/task while the paper
defines the parent benchmark" is the EXPECTED shape of a variant and is CONSISTENT - the
variant stage already handles it. Do NOT report that as an inconsistency. Only report an
inconsistency if the paper has nothing to do with the entry at all (e.g. it never mentions
the dataset or task the entry names).

Return ONLY JSON:
{{"consistent": bool,
  "issue": "ok|paper_does_not_use_this_dataset|task_mismatch|entry_conflates_two_things|cannot_tell",
  "evidence": string,
  "what_paper_actually_evaluates_on": string|null,
  "confidence": number}}"""

def main():
    wd = {x['benchmark']: x for x in json.load(open(f'{D}/_website_data.json'))}
    todo = []
    for f in sorted(glob.glob(f'{AUD}/*.json')):
        d = json.load(open(f))
        if d.get('flag'): continue
        if '--redo' not in sys.argv and d.get('source_record_consistent') is not None: continue
        todo.append((f, d))
    print(f"source-record consistency check on {len(todo)} entries", flush=True)
    if todo:
        config.require_endpoint(); config.api_key()

    def do(item):
        f, d = item
        w = wd.get(d['benchmark'], {})
        ax = d.get('arxiv')
        _t = fulltext(ax) if ax else None        # shared channel: LaTeX -> PDF -> ar5iv
        abstract = (_t or "")[:3000]
        ck = _ck("srcrec", SRC_VERSION, STRONG, d['benchmark'], d.get('paperId'))
        o = cache_get(ck)
        if o is None:
            o = jparse(llm(P.format(bench=d['benchmark'], domain=w.get('domain'),
                                    sota=str(w.get('sota'))[:200], paper=w.get('paper'),
                                    title=d.get('resolved_paper'), abstract=abstract or '(unavailable)',
                                    is_variant=d.get('is_variant'), parent=d.get('parent_benchmark'),
                                    defines=d.get('defining_paper_defines')))) or {}
            cache_put(ck, o)
        d['source_record_consistent'] = o.get('consistent')
        d['source_record_issue'] = o.get('issue')
        d['source_record_evidence'] = o.get('evidence')
        d['paper_actually_evaluates_on'] = o.get('what_paper_actually_evaluates_on')
        # This check has no reliable threshold, so it NEVER auto-skips a benchmark: a false
        # positive would silently drop a good one. It only produces a human review queue.
        d['source_record_review'] = (o.get('consistent') is False)
        d.setdefault('provenance', {})['source_record_version'] = SRC_VERSION
        json.dump(d, open(f, 'w'), ensure_ascii=False, indent=1)
        return d

    out = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for fu in as_completed([ex.submit(do, t) for t in todo]):
            try: out.append(fu.result())
            except Exception as e: print("  err", str(e)[:60], flush=True)

    from collections import Counter
    bad = [d for d in out if d.get('source_record_consistent') is False]
    json.dump([{ "benchmark": d['benchmark'], "issue": d.get('source_record_issue'),
                 "evidence": d.get('source_record_evidence'),
                 "resolved_paper": d.get('resolved_paper'),
                 "paper_actually_evaluates_on": d.get('paper_actually_evaluates_on'),
                 "n_tests_on_it": d.get('n_tests_on_it') } for d in bad],
              open(f"{D}/_source_record_review.json", 'w'), ensure_ascii=False, indent=1)
    cost = usage[0]/1e6*1.25 + usage[1]/1e6*10.0
    print(f"\n=== {len(out)} checked | ${cost:.2f} ===")
    print(f"  issues: {dict(Counter(d.get('source_record_issue') for d in out))}")
    print(f"  queued for human review (NOT skipped): {len(bad)} -> {D}/_source_record_review.json")
    for d in bad[:12]:
        print(f"   {d['benchmark'][:44]:46} {d.get('source_record_issue')}")
        print(f"      {(d.get('source_record_evidence') or '')[:100]}")

if __name__ == "__main__": main()
