#!/usr/bin/env python3
"""Evidence-backed re-judgement of `method_type` and `repro`.

The extractor emits `method_type` and `repro` as bare labels; only the SCORE carries a mandatory
`score_evidence_quote` and a mechanical check that the quote occurs in the paper. These two labels
decide whether a row can count as a comparable agent, so they need evidence of their own:

  * `repro` decides whether a third party could re-run the system (R0 / R1 / R2).
  * `method_type` decides whether a row counts as an agent at all.

For every row, ONE call re-judges BOTH labels and must return a verbatim quote for each. Each quote
is then checked MECHANICALLY against the source text, exactly as scores are: a quote that does not
occur in the paper is not evidence. A label whose quote fails validation is recorded as `unknown`
rather than kept - and an `unknown` must never be used to exclude a benchmark, only a
positively-evidenced label may.

One call for both labels rather than two: same input text, two outputs. The cost is in the
prompt, so asking twice would double the cost for no extra evidence.
"""
import os, json, re, glob, sys, time, threading, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from fulltext_lib import fulltext, window_around, strip_preamble
import litellm
import config
litellm.drop_params = True

D = config.D
AUD = f"{D}/_v3_audit"
MR_VERSION = "mr3"  # part of the cache key
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
LLMW = 10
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
    try: json.dump(v, open(f"{LLMC}/{k}.json", 'w'), ensure_ascii=False)
    except Exception: pass

def llm(p, maxtok=1600):
    """The answer carries TWO verbatim quotes from a paper, so maxtok is generous: a lower ceiling
    cuts the JSON mid-string, and a retry hits the same ceiling."""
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

def _norm(s):
    return re.sub(r'\s+', ' ', s or '').strip().lower()

def quote_occurs(body, quote, minlen=25):
    r"""Mechanical: does this quote actually appear in the paper?

    The same gate the scores get, with the same span fallback as `quote_in()` in the extractor, so
    the two gates agree about what counts as a quote. Verbatim matching alone rejects quotes whose
    content is plainly in the paper: a model that drops a `\cite{}` or swaps a connective would void
    the label the quote supports.

    A paraphrase usually differs in the MIDDLE, which the prefix rule cannot catch. Hence the sliding
    spans below: a run of consecutive words found anywhere in the source is evidence that the
    sentence is real, while a fabricated sentence shares no such run.
    """
    if not body or not quote: return False
    q = _norm(quote)
    if len(q) < minlen: return False
    b = _norm(body)
    if q in b: return True
    # LaTeX often splits a sentence across a table cell boundary; a solid prefix still counts.
    head = q[:max(minlen, int(len(q) * 0.6))]
    if head in b:
        return True
    # A long consecutive word run, anywhere in the source. 12 words is well past the length at
    # which two independently written sentences coincide, so this admits paraphrase without
    # admitting invention.
    w = q.split()
    for span in (12, 9):
        if len(w) < span:
            continue
        if any(" ".join(w[i:i + span]) in b for i in range(0, len(w) - span + 1)):
            return True
    return False

P = """Paper under review. Judge TWO properties of one reported system, and quote the paper for each.

SYSTEM
  name     : {method}
  backbone : {backbone}
  reported : {score} ({metric}) on the benchmark "{bench}"

PAPER TEXT
{body}

1. method_type - how many agents, and do they talk to each other?
   model        = a plain LLM / prompting / fine-tuned model, no agent loop
   single_agent = ONE agent: tool use, ReAct, chain-of-thought, self-refine, planning loop
   multi_agent  = TWO OR MORE distinct agents/roles that EXCHANGE MESSAGES with each other
   A single agent calling tools repeatedly is single_agent, not multi_agent.
   A pipeline of prompts with no inter-agent communication is not multi_agent.

2. repro - could a third party re-run THIS system?
   R2 = public runnable code/repo for this system, plus enough setup detail
   R1 = partial: code promised or partially released, or full method detail but no code
   R0 = results claimed only; no code and not enough detail to reimplement

RULES
  * For EACH property give `*_quote`: an EXACT sentence copied verbatim from the PAPER TEXT
    above that supports your label. Do not paraphrase, do not invent, do not quote this prompt.
  * If the paper does not say enough to support a label, return "unknown" for that label and
    null for its quote. "unknown" is the correct answer when the evidence is absent -- it is
    never better to guess, because a guessed label silently decides whether a benchmark counts.
  * But "unknown" means the evidence is MISSING, not that the system is not an agent. If the
    text shows this is an ordinary model, a fine-tuned network, or a classical method with no
    agent loop at all, that is positive evidence for "model" -- say so and quote it. Reporting
    "unknown" for a gradient-boosted tree or a vision backbone throws away a clear answer.
  * A repo URL, a "code is available at ..." sentence, or an artifact/reproducibility statement
    is the strongest evidence for R2. Absence of such a sentence is NOT proof of R0; say
    "unknown" unless the paper positively indicates code/detail is unavailable.

Return ONLY JSON:
{{"method_type": "model|single_agent|multi_agent|unknown",
  "method_type_quote": string|null,
  "n_agents": number|null,
  "repro": "R0|R1|R2|unknown",
  "repro_quote": string|null,
  "code_url": string|null,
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
    print(f"method_type + repro re-judged with evidence on {len(jobs)} rows", flush=True)

    def do(job):
        f, d, i = job
        r = d['leaderboard'][i]
        ax = r.get('arxiv')
        raw = (fulltext(ax) or "") if ax else ""
        # Give the judge the WHOLE paper. With a truncated text the judge answers "the text does
        # not describe this method" -- truthfully, about the fragment it was handed -- and the
        # label becomes `unknown`.
        body = strip_preamble(raw) if raw else ""
        # The paper is part of the key. Keyed on the version stamp alone, a stage that reads the
        # full text would keep returning answers computed against an earlier full text.
        ck = _ck("mr", MR_VERSION, MINI, d['benchmark'], r.get('method'), r.get('score'),
                 hashlib.sha1(body.encode()).hexdigest()[:12])
        o = cache_get(ck)
        if o is None:
            # Distinguish "the judge said it cannot tell" from "the call or the parse failed".
            # A fault is retried; a verdict is kept.
            raw_out = None
            for attempt in range(3):
                try:
                    raw_out = llm(P.format(bench=d['benchmark'], method=r.get('method'),
                                           backbone=r.get('backbone'), score=r.get('score'),
                                           metric=r.get('metric'), body=body))
                except Exception as e:
                    o = {"_error": f"llm_failed: {str(e)[:60]}"}; continue
                o = jparse(raw_out)
                if o is not None:
                    break
                o = {"_error": "unparseable_json"}
            o = o or {"_error": "no_response"}
            # A failure is not a result. A cached fault would be read from disk by every later run
            # and the model would never be called again. Verdicts are cached; faults are retried.
            if not o.get("_error"):
                cache_put(ck, o)
        # mechanical validation of BOTH quotes, on the same terms scores get
        # Validate against the FULL paper, not just the shown window: a correct quote from
        # elsewhere in the paper is still a correct quote.
        full = strip_preamble(raw) or body
        o['_mt_quote_ok'] = quote_occurs(full, o.get('method_type_quote'))
        o['_rp_quote_ok'] = quote_occurs(full, o.get('repro_quote'))
        o['_had_body'] = bool(body)
        return (f, i, o)

    config.require_endpoint()
    config.api_key()
    results = []
    with ThreadPoolExecutor(max_workers=LLMW) as ex:
        for fu in as_completed([ex.submit(do, j) for j in jobs]):
            try: results.append(fu.result())
            except Exception as e: print("  err", str(e)[:60], flush=True)

    files = {}
    from collections import Counter
    stat = Counter()
    for f, i, o in results:
        if f not in files: files[f] = json.load(open(f))
        row = files[f]['leaderboard'][i]
        old_mt, old_rp = row.get('method_type'), row.get('repro')

        mt, rp = o.get('method_type'), o.get('repro')
        # A label survives only if its quote survived the mechanical check. Unverified ->
        # "unknown", which downstream must treat as "cannot exclude on this basis".
        if mt in ("model", "single_agent", "multi_agent") and o.get('_mt_quote_ok'):
            row['method_type_verified'] = mt
            row['method_type_evidence'] = o.get('method_type_quote')
        else:
            row['method_type_verified'] = "unknown"
            row['method_type_evidence'] = None
            # Three cases are kept apart. The judge saying "I cannot tell from this paper" is a
            # VERDICT and reads as one; a quote that failed to match is a different situation; and
            # a parse failure is not a finding at all.
            row['method_type_rejected'] = (o.get('_error')
                                           or ("judge_abstained" if mt in (None, "unknown")
                                               else "quote_not_in_source"))
            # Keep the quote that FAILED, not only the fact that one did. `quote_not_in_source` on
            # its own cannot be reviewed: it is the same string whether the model invented a
            # sentence or `quote_occurs` was too strict to match a real one, and those call for
            # opposite fixes.
            row['method_type_quote_rejected'] = o.get('method_type_quote')
            row['method_type_claimed'] = mt
        if rp in ("R0", "R1", "R2") and o.get('_rp_quote_ok'):
            row['repro_verified'] = rp
            row['repro_evidence'] = o.get('repro_quote')
        else:
            row['repro_verified'] = "unknown"
            row['repro_evidence'] = None
            row['repro_rejected'] = (o.get('_error')
                                     or ("judge_abstained" if rp in (None, "unknown")
                                         else "quote_not_in_source"))
            row['repro_quote_rejected'] = o.get('repro_quote')
            row['repro_claimed'] = rp
        row['n_agents'] = o.get('n_agents')
        row['code_url'] = o.get('code_url')
        stat[f"mt {old_mt}->{row['method_type_verified']}"] += 1
        stat[f"rp {old_rp}->{row['repro_verified']}"] += 1

    for f, d in files.items():
        d.setdefault('provenance', {})['method_repro_version'] = MR_VERSION
        json.dump(d, open(f, 'w'), ensure_ascii=False, indent=1)

    cost = usage[0]/1e6*0.25 + usage[1]/1e6*2.0
    print(f"\n=== method_type + repro: {len(results)} rows | ${cost:.2f} ===")
    mtv = Counter(r.get('method_type_verified') for f in files.values() for r in f.get('leaderboard', []) if 'method_type_verified' in r)
    rpv = Counter(r.get('repro_verified') for f in files.values() for r in f.get('leaderboard', []) if 'repro_verified' in r)
    print(f"  method_type (evidence-backed): {dict(mtv)}")
    print(f"  repro       (evidence-backed): {dict(rpv)}")
    print("  biggest label changes:")
    for k, v in stat.most_common(14):
        if '->' in k and k.split('->')[0].split(' ',1)[1] != k.split('->')[1]:
            print(f"    {v:5}  {k}")

if __name__ == "__main__": main()
