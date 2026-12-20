#!/usr/bin/env python3
"""Pick the benchmarks worth auditing out of the pool the citation graph turned up.

The graph finds every benchmark the corpus's papers cite, which is not the same as every benchmark
worth measuring against. Most of the pool fails on grounds that have nothing to do with quality:
a robot-manipulation suite wants joint trajectories, an image-editing benchmark wants an image
back, a credentialed clinical dataset cannot be downloaded, and a coding benchmark is the thing
this project is generalising away FROM.

What the project needs is narrow and worth stating: a benchmark a text-and-tools agent can attempt
END TO END and be scored on automatically, that is not about writing code, whose evaluation set is
one task rather than a suite average, and on which somebody has plausibly run a MULTI-AGENT system
-- because with no opponent there is nothing to measure the coding agent against, and that is the
whole question.

Mechanical facts filter first (kind, year, citations, already in the corpus). Everything after that
is a judgment about fit, so it is judged, with the reason kept.

    python select_candidates.py --estimate
    python select_candidates.py --judge          # score them, write _candidate_fit.json
    python select_candidates.py --apply --n=100  # append the top N to the watchlist as tier T1c
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
D = config.D
FIT_VERSION = "fit1"
OUT = f"{D}/_candidate_fit.json"
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]

# No floor. A recently published benchmark has few citations because it is new, not because it is
# unimportant, and those are the ones most likely to carry a fresh multi-agent opponent.
MIN_CITATIONS = 0
MIN_YEAR = 2023
# Domains where the answer is not text, or the environment is not something a language agent drives.
# Not a quality judgment -- RLBench is an excellent benchmark that wants joint trajectories.
HARD_OUT = {"embodied_robotics"}


def K(s):
    return re.sub(r'[^a-z0-9]', '', str(s or '').lower())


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


P = """A research project measures a single general coding agent -- run directly, with a shell and
tools, no orchestration -- against multi-agent systems on tasks that are NOT software engineering.
The question it answers is whether the general agent generalises. To ask that on a benchmark, the
benchmark must supply an OPPONENT: a published multi-agent system with a score on it.

Judge whether this benchmark can host that comparison.

  name:      {name}
  title:     {title}
  year:      {year}   citations: {cit}   domain tag: {domain}
  abstract:  {abstract}

Answer these, in order of how often they decide it:

  attemptable  -- can an agent with a shell, a filesystem, network access and an LLM attempt the
                  task end to end? Reading images is fine; PRODUCING an image, driving a robot,
                  controlling physical hardware, or speaking over live audio is not. Nor is a task
                  whose environment is a proprietary or licensed simulator.
  scoreable    -- is there an automatic scorer, or a gold answer a script can check? An LLM judge
                  counts. A benchmark scored by human raters does not.
  obtainable   -- is the data public? Credentialed access (PhysioNet, a signed DUA, an application
                  form) means we cannot run it, however good it is.
  not_coding   -- is the task something other than writing, repairing or reasoning about program
                  code? This project is measuring generalisation AWAY from software engineering, so
                  a coding benchmark answers a question it is not asking. Text-to-SQL and formal
                  theorem proving count as coding.
  atomic       -- is it ONE task with ONE evaluation set, rather than a suite whose headline number
                  averages over sub-benchmarks? A suite average cannot be compared row to row.
  has_task     -- does the benchmark itself define the task, the split and the metric? A raw corpus
                  that every paper cuts its own cohort from (MIMIC-IV) is not a benchmark for this
                  purpose, because no two papers' numbers are comparable.
  opponents    -- how likely is it that a published MULTI-AGENT system reports a score on this?
                  High for agentic domains -- web navigation, tool use, computer use, agentic
                  search and RAG, scientific discovery, competitive games, security. Low for a
                  benchmark that measures a MODEL's knowledge or calibration, where the entrants
                  are all plain models under different prompts.

Reply with JSON only:
{{"attemptable": true|false, "scoreable": true|false, "obtainable": true|false,
  "not_coding": true|false, "atomic": true|false, "has_task": true|false,
  "opponents": "high"|"medium"|"low",
  "fit": 0-10,
  "task": "<what the agent is actually asked to do, one clause>",
  "why": "<the one fact that decides this, one sentence>"}}"""


def judge(x):
    ck = _ck("candfit", FIT_VERSION, x.get("arxiv") or x.get("name"))
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(
                name=x.get("name"), title=str(x.get("title"))[:200], year=x.get("year"),
                cit=x.get("citations"), domain=x.get("domain"),
                abstract=str(x.get("abstract") or "")[:1600]))) or {}
        except Exception:
            return None
        if "fit" in got:
            cache_put(ck, got)
    return got


def backlog_pool():
    """The un-audited records that CAN still be audited.

    Records with no defining paper are left out: the pipeline audits a benchmark by sweeping the
    papers that CITE its defining paper, so with no defining paper there is nothing to sweep.
    That is a mechanical exclusion, not a judgment about worth.

    Their stored multi-agent row counts are not used to screen them, because those labels come
    from earlier extractor versions and were never verified. So these are judged on what the
    benchmark IS, exactly like a candidate that has never been touched.
    """
    M = json.load(open(f"{D}/_backlog_meta.json"))
    out = []
    for k, v in M.items():
        if not v.get("paperId"):
            continue
        out.append({"name": v["benchmark"], "raw_ma": v.get("raw_ma") or 0,
                    "title": v.get("title") or v.get("resolved_paper"),
                    "year": v.get("year"), "citations": v.get("resolved_citations") or 0,
                    "arxiv": v.get("arxiv"), "domain": v.get("benchmark_type"),
                    "abstract": v.get("abstract"), "key": "backlog::" + k,
                    "legitimacy": v.get("legitimacy"), "n_name_match": v.get("n_name_match")})
    return out


def pool():
    """The mechanically eligible candidates, with their abstracts joined back on."""
    raw = json.load(open(f"{D}/_missing_benchmarks.json"))
    cls = json.load(open(f"{D}/_missing_classified.json"))
    have = set()
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try: d = json.load(open(f))
        except Exception: continue
        have.add(K(d["benchmark"])); have.add(K(d.get("arxiv")))
        for a in (d.get("aliases") or []):
            have.add(K(a))
    for x in json.load(open(f"{D}/_website_data.json")):
        have.add(K(x.get("benchmark"))); have.add(K(x.get("arxiv_id")))
    have.discard("")

    out = []
    for k, c in cls.items():
        if c.get("kind") != "benchmark":
            continue
        if (c.get("year") or 0) < MIN_YEAR or (c.get("citations") or 0) < MIN_CITATIONS:
            continue
        if c.get("domain") in HARD_OUT:
            continue
        if K(c.get("name")) in have or K(c.get("arxiv")) in have:
            continue
        r = raw.get(k) or {}
        out.append({**c, "abstract": r.get("abstract"), "key": k})
    return out


def main():
    BACKLOG = "--backlog" in sys.argv
    cands = backlog_pool() if BACKLOG else pool()
    if BACKLOG:
        globals()["OUT"] = f"{D}/_backlog_fit.json"
    print(f"{len(cands)} " + ("un-audited records with a resolved defining paper"
          if BACKLOG else f"candidates: benchmark, {MIN_YEAR}+, >={MIN_CITATIONS} citations, "
                          f"not already in the corpus, not embodied"))
    print(f"estimate ${len(cands)*1500/1e6*0.75 + len(cands)*260/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return

    scored = {}
    if os.path.exists(OUT) and "--judge" not in sys.argv:
        scored = json.load(open(OUT))["candidates"]
    else:
        config.require_endpoint(); config.api_key()
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(judge, c): c for c in cands}
            for i, fu in enumerate(as_completed(futs)):
                c = futs[fu]
                try: o = fu.result()
                except Exception: o = None
                if o:
                    scored[c["key"]] = {**{k: c.get(k) for k in
                                           ("name", "title", "year", "citations", "arxiv", "domain")}, **o}
                if (i + 1) % 100 == 0:
                    print(f"  judged {i+1}/{len(cands)}", flush=True)
        json.dump({"version": FIT_VERSION, "candidates": scored}, open(OUT, "w"),
                  ensure_ascii=False, indent=1)
        print(f"written {OUT}")

    GATES = ("attemptable", "scoreable", "obtainable", "not_coding", "atomic", "has_task")

    # The `attemptable` gate says producing an image is not attemptable, and the judge sometimes
    # answers the gate true and then describes exactly such a task in the next field ("edit images
    # according to text instructions"). Its own description is the check: when the task is to
    # PRODUCE a picture, a video, audio or a 3D scene, no shell-and-LLM agent can attempt it
    # whatever the gate said.
    PRODUCES = re.compile(r"\b(generate|edit|synthesi[sz]e|render|produce|create)\b.{0,24}"
                          r"\b(image|video|figure|picture|scene|3d|illustration|audio|speech)", re.I)
    for v in scored.values():
        if v.get("attemptable") and PRODUCES.search(str(v.get("task") or "")):
            v["attemptable"] = False
            v["gate_override"] = "task is to produce an image, video, audio or 3D content"
    ok = [v for v in scored.values() if all(v.get(g) for g in GATES)]
    from collections import Counter
    print(f"\n{len(scored)} judged · {len(ok)} pass every gate")
    for g in GATES:
        print(f"   fails {g:12} {sum(1 for v in scored.values() if not v.get(g))}")
    print("   opponents: " + " · ".join(f"{k} {v}" for k, v in
                                        Counter(v.get("opponents") for v in ok).most_common()))

    # An opponent is the point, so it outranks raw popularity; citations break ties inside a band.
    # The cut is on quality (fit of 5 or more), not on a round number: taking exactly N would
    # reach past the last benchmark worth auditing.
    rank = {"high": 0, "medium": 1, "low": 2}
    ok.sort(key=lambda v: (rank.get(v.get("opponents"), 3), -(v.get("fit") or 0),
                           -(v.get("citations") or 0)))
    # `opponents` is asked, ranked on, and NOT used to reject. Predicting who has reported on a
    # benchmark is the audit's entire job; screening candidates by guessing that answer first is
    # circular, and an abstract cannot show it: a benchmark built to test single models' knowledge
    # can still be one that agent systems report on constantly.
    #
    # The six gates are different in kind: they ask whether the benchmark is USABLE -- can an agent
    # attempt it, can a script score it, is the data public, is it coding, is it a suite, does it
    # define its own task. Those are properties of the benchmark, and an abstract does establish
    # them.
    top = [v for v in ok if (v.get("fit") or 0) >= 5]
    cap = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--n=")), None)
    if cap:
        top = top[:int(cap)]
    print(f"\ntop {len(top)} by opponent likelihood, then fit, then citations:")
    print(f"   {'name':26}{'yr':>5}{'cit':>6}{'fit':>5}  {'opp':7}{'domain':18}task")
    for v in top[:40]:
        print(f"   {str(v['name'])[:24]:26}{str(v.get('year') or '?'):>5}{v.get('citations') or 0:>6}{v.get('fit',0):>5}  "
              f"{str(v.get('opponents'))[:6]:7}{str(v.get('domain'))[:16]:18}{str(v.get('task'))[:56]}")
    print(f"   ... {len(top)-40} more" if len(top) > 40 else "")
    print("   domains: " + " · ".join(f"{k} {v}" for k, v in
                                      Counter(v.get("domain") for v in top).most_common()))

    if "--apply" in sys.argv:
        W = json.load(open(f"{D}/_website_data.json"))
        by_name = {K(x.get("benchmark")): x for x in W}

        # Named by hand, for reasons the judge cannot see. Two are already on the watchlist at a
        # tier the pipeline does not run, so they are promoted rather than duplicated.
        PROMOTE = ["Humanity's Last Exam (HLE)", "OfficeQA / OfficeQA Pro"]
        ADD = [
            {"benchmark": "Mind2Web 2 (agentic search, Agent-as-a-Judge)", "arxiv_id": "2506.21506",
             "domain": "web_gui", "year": 2025, "citations": 60,
             "tier_reason": "named: agentic search with an official leaderboard. 120 of its 130 "
                            "tasks are a PRIVATE test set scored by submission, so only the 10 "
                            "public dev tasks can be run locally"},
            {"benchmark": "tau2-bench (dual-control Telecom/retail/airline)", "arxiv_id": "2506.07982",
             "domain": "tool_use", "year": 2025, "citations": 362,
             "tier_reason": "named: successor to tau-bench, adds dual-control where the user also "
                            "calls tools. The official board carries only plain models, so any "
                            "multi-agent opponent has to come from the citing literature"},
            {"benchmark": "LegalBench (162 legal reasoning tasks)", "arxiv_id": "2308.11462",
             "domain": "legal", "year": 2023, "citations": 472,
             "tier_reason": "named: replaces LexGLUE, whose reporting stopped in 2023 and which "
                            "has no multi-agent row at all"},
        ]
        added = 0
        for nm in PROMOTE:
            x = by_name.get(K(nm))
            if x is not None:
                x["tier"], x["selection_round"] = "T1c", FIT_VERSION
                added += 1
        for a in ADD:
            if K(a["benchmark"]) in by_name:
                continue
            W.append({**a, "tier": "T1c", "modality": "text", "benchmark_type": "atomic",
                      "paper": f"https://arxiv.org/abs/{a['arxiv_id']}",
                      "confidence": "unverified", "selection_round": FIT_VERSION})
            added += 1
        names = {K(x.get("benchmark")) for x in W}
        for v in top:
            if K(v["name"]) in names:
                continue
            W.append({"benchmark": v["name"], "tier": "T1c", "arxiv_id": v.get("arxiv"),
                      "domain": v.get("domain"), "modality": "text",
                      "tier_reason": f"citer-graph candidate, fit {v.get('fit')}/10, "
                                     f"opponents {v.get('opponents')}: {v.get('why')}",
                      "year": v.get("year"), "citations": v.get("citations"),
                      "paper": f"https://arxiv.org/abs/{v.get('arxiv')}" if v.get("arxiv") else None,
                      "benchmark_type": "atomic", "confidence": "unverified",
                      "selection_round": FIT_VERSION, "task": v.get("task")})
            added += 1
        json.dump(W, open(f"{D}/_website_data.json", "w"), ensure_ascii=False, indent=1)
        print(f"\nappended {added} to the watchlist as tier T1c "
              f"(run: python _audit_t1_v3.py --tier T1c)")
    print(f"tokens in/out {usage[0]}/{usage[1]} | "
          f"${usage[0]/1e6*0.75 + usage[1]/1e6*4.5:.2f}")


if __name__ == "__main__":
    main()
