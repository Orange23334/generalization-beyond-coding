#!/usr/bin/env python3
"""Standalone testability stage.

Recomputes ONLY the testability fields on existing audit records and writes them back in
place. Does not touch identity, citers, extraction or the leaderboard - none of which depend
on testability. One LLM call per benchmark.

Rules:
  - full-text fetch failures are detected in CODE and yield testability_status="unknown"
    instead of a spurious `proprietary_access` blocker
  - the prompt states explicitly that spot-checks are NOT human_judging_at_scale
  - `proprietary_access` requires POSITIVE evidence; public repo/dataset links are proof of
    the opposite
"""
import os
import json, re, os, sys, glob, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from fulltext_lib import fulltext, source_of
import litellm
litellm.drop_params = True
import config

# The data root, the endpoint, the model name and the keys are decided in config.py.
D = config.D
AUD, FT, LLMC = f"{D}/_v3_audit", f"{D}/_p2_fulltext", f"{D}/_llm_cache"
TESTABILITY_VERSION = "t5"   # t5: blocker quotes mechanically checked; a self-contradictory judgement goes to review, not to "runnable"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]
VALID = {"human_judging_at_scale", "long_horizon_simulation", "proprietary_access"}
BAD_TEXT = ("conversion to html had a fatal error", "no content available",
            "this document may be truncated", "untitled document")

def llm(p, maxtok=700):
    last = None
    for a in range(5):
        with _lk: k = config.api_key(_gk[0]); _gk[0] += 1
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

def usable_text(t):
    """Mechanical: is this full text actually usable? (fetch failures must not become blockers)"""
    if not t or len(t.strip()) < 1500: return False
    low = t[:4000].lower()
    return not any(b in low for b in BAD_TEXT)

def quote_occurs(body, quote, minlen=25):
    """Mechanical: does the cited sentence actually appear in the paper?

    The same gate scores get. Whitespace is normalised because LaTeX wraps lines mid-sentence;
    nothing else is relaxed. A quote too short to be distinctive proves nothing, so it fails.
    """
    if not body or not quote: return False
    q = re.sub(r'\s+', ' ', quote).strip().lower()
    if len(q) < minlen: return False
    b = re.sub(r'\s+', ' ', body).lower()
    if q in b: return True
    head = q[:max(minlen, int(len(q) * 0.6))]   # tolerate a sentence split across a table cell
    return head in b

P = """Benchmark under audit: "{bench}"
Defining paper: {paper}

PAPER TEXT:
{body}

Decide whether an EXTERNAL TEAM can practically RUN this benchmark once.

Large token counts, paid APIs, live web access and GPU compute are ACCEPTABLE - they are only
cost, never blockers. Exactly three things are blockers:
  - human_judging_at_scale : scoring REQUIRES human raters for the main results.
      NOT a blocker: an LLM-as-judge, automatic metrics, or human SPOT-CHECKS / small
      validation samples / annotation done once when building the dataset.
  - long_horizon_simulation: ONE rollout spans a very long simulated horizon (e.g. a full
      simulated year, thousands of sequential steps per single episode). State the evidence.
      Do NOT infer this merely because the domain is a game or an environment.
  - proprietary_access     : the benchmark data/code CANNOT be obtained - closed source,
      private/gated data, or restricted licence. A public GitHub/HuggingFace/figshare link,
      or a statement that data and code are available, is PROOF THIS IS NOT A BLOCKER.
      Default to NOT proprietary unless there is positive evidence of restriction.

If the text does not give you enough evidence for a blocker, return NO blocker and say so.

Return ONLY JSON:
{{"blockers": [string], "blocker_evidence": string,
  "n_instances": int|null, "steps_per_episode": int|null, "est_tokens_per_instance": int|null,
  "needs_simulator": bool, "needs_live_web": bool, "needs_paid_api": bool,
  "human_judge_role": "none|llm_judge|spot_check|large_scale",
  "access": "open|gated|proprietary|unstated",
  "evidence_quote": string, "confidence": number}}"""

def main():
    only = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--only=')), None)
    files = sorted(glob.glob(f'{AUD}/*.json'))
    todo = []
    for f in files:
        d = json.load(open(f))
        if d.get('flag'): continue                     # aggregators / no_defining_paper: skip
        if '--only-unknown' in sys.argv and d.get('testability_status') != 'unknown_no_fulltext':
            continue                                   # only recompute what actually changed
        if only and only.lower() not in d['benchmark'].lower():
            continue                                   # single-benchmark check before a full re-run
        todo.append((f, d))
    print(f"patching testability on {len(todo)} records (identity/leaderboard untouched)", flush=True)
    if todo:
        config.require_endpoint(); config.api_key()

    def do(item):
        f, d = item
        ax = (d.get('testability_facts') or {}).get('_arxiv') or d.get('arxiv')
        body = fulltext(ax) if ax else None      # shared channel: LaTeX -> PDF -> ar5iv
        ok = usable_text(body)
        if not ok:
            body = d.get('resolved_paper') or d.get('benchmark')
        o = jparse(llm(P.format(bench=d['benchmark'], paper=d.get('resolved_paper'),
                                body=(body or '')[:30000]))) or {}
        blockers = [b for b in (o.get('blockers') or []) if b in VALID]
        # code-side guards
        if o.get('human_judge_role') == 'large_scale' and 'human_judging_at_scale' not in blockers:
            blockers.append('human_judging_at_scale')
        if o.get('access') != 'proprietary' and 'proprietary_access' in blockers:
            blockers.remove('proprietary_access')      # needs positive evidence
        if not ok:
            blockers = []                              # no usable text -> cannot claim a blocker
        # A blocker must be EVIDENCED, on the same terms a score is: the quote has to occur in
        # the paper, or the blocker is an unsupported assertion and is dropped.
        #
        # Only the "did this sentence actually appear" step is mechanical. Whether the paper
        # requires human scoring stays a reading task for the model -- a benchmark can report
        # automatic metrics AND still need human judging for its headline result, so the
        # presence of an automatic metric must not be used to overrule the reading.
        #
        # Without this check a benchmark that reports automatic metrics could be excluded for
        # human judging on an unverified claim. The prompt already draws the distinction that
        # matters -- humans annotating during dataset CONSTRUCTION is not humans scoring RUNS --
        # and an unverifiable quote is how that distinction gets lost.
        ev = o.get('blocker_evidence') or o.get('evidence_quote')
        contradictory = False
        if blockers and ok:
            if quote_occurs(body, ev):
                o['blocker_evidence_verified'] = True
            else:
                o['blocker_evidence_verified'] = False
                o['blockers_rejected'] = list(blockers)
                o['blockers_rejected_reason'] = 'quote_not_in_source' if ev else 'no_quote_given'
                # Dropping the blocker is right when it was a bare assertion. It is NOT right
                # when the judge's own structured field positively asserts the blocking
                # condition and only its quote is unusable: that is a self-contradictory
                # judgement, and resolving it silently towards "runnable" is as consequential
                # as resolving it towards "excluded" -- it admits a benchmark we may not be
                # able to score, and spends the run budget finding out. Send it to review.
                contradictory = (o.get('human_judge_role') == 'large_scale'
                                 or o.get('access') == 'proprietary')
                blockers = []
        o['blockers'] = blockers
        o['blocker_evidence_contradictory'] = contradictory
        o['full_text_used'] = bool(ok)
        o['testability_status'] = ('contradictory_evidence' if contradictory
                                   else ('ok' if ok else 'unknown_no_fulltext'))
        n, tp = o.get('n_instances'), o.get('est_tokens_per_instance')
        o['est_total_tokens'] = n * tp if isinstance(n, int) and isinstance(tp, int) else None
        # None = unknown, which lands in the human review queue. Unknown never excludes a
        # benchmark, but it also must not silently certify one as runnable.
        d['testable'] = None if (contradictory or not ok) else (len(blockers) == 0)
        d['blockers'] = blockers
        d['blocker_evidence'] = o.get('blocker_evidence')
        d['testability_status'] = o['testability_status']
        d['testability_facts'] = o
        d.setdefault('provenance', {})['testability_version'] = TESTABILITY_VERSION
        json.dump(d, open(f, 'w'), ensure_ascii=False, indent=1)
        return d

    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fu in as_completed([ex.submit(do, t) for t in todo]):
            try: out.append(fu.result())
            except Exception as e: print("  err", str(e)[:60], flush=True)

    from collections import Counter
    bl = Counter()
    for d in out:
        for b in (d.get('blockers') or []): bl[b] += 1
    cost = usage[0]/1e6*0.25 + usage[1]/1e6*2.0
    print(f"\n=== patched {len(out)} | ${cost:.2f} ===")
    print(f"  testable={sum(1 for d in out if d.get('testable') is True)} "
          f"| blocked={sum(1 for d in out if d.get('testable') is False)} "
          f"| unknown(no fulltext)={sum(1 for d in out if d.get('testable') is None)}")
    print(f"  blockers: {dict(bl)}")
    for d in out:
        if d.get('testable') is False:
            print(f"   BLOCKED {d['benchmark'][:38]:40} {d.get('blockers')}")
            print(f"           {(d.get('blocker_evidence') or '')[:100]}")

if __name__ == "__main__": main()
