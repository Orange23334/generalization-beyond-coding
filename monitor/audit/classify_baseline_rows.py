#!/usr/bin/env python3
"""Split the defining paper's rows into what it compared against and what it built.

`SELF_TABLE_P` asks the defining paper for every system it scores other than its own headline
entry, and everything that comes back is filed as a baseline. That is the wrong cut for a paper
that reports its system under several backbones. An example with two tables:

    Baseline Performance of LLMs Without Solver Integration     GPT-4 0.524 · GPT-3.5 0.471
    Enhancements from Solver Integration ...                    GPT-4 0.687 · GPT-4 0.700 · 0.761

Both label their rows `GPT-4`. In the first that is a plain model; in the second it is the
backbone of the paper's own multi-agent solver, and the row is the system, not a baseline.

The evidence to tell them apart is the table's caption, and it is already recorded. A regular
expression over the captions leaves most rows unclassified and misreads some captions, so the
caption, the row label, and the row's own columns go to a model, which answers one question.

What changes downstream is only how the row is BANDED. A system row moves out of the reference
frame and in among the results, where it is ranked and where its repository matters. The number,
the quote and every verdict on it are untouched.

    python classify_baseline_rows.py --estimate
    python classify_baseline_rows.py --apply
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
D = config.D
BL_VERSION = "bl1"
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


def llm(prompt, maxtok=350):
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


P = """This row is from the paper that DEFINES the benchmark "{bench}". Is it something the paper
compared against, or something the paper built?

  the table is of:  {caption}
  the row's group:  {group}
  the row is:       {label}
  its columns:      {cols}
  the paper proposes: {system}

A defining paper reports both. It runs baselines -- other systems, plain models, human performance
-- to establish what the benchmark is like. And it reports its own system, often once per backbone,
so a row labelled `GPT-4` can be a plain GPT-4 or can be the paper's own method running on GPT-4.
The table's caption is usually what distinguishes them: "Baseline Performance of LLMs Without
Solver Integration" against "Enhancements from Solver Integration".

The columns help too. A table that reports an improvement over a baseline is reporting the paper's
own contribution; a table of plain model scores is not.

Reply with JSON only:
{{"kind": "baseline" | "the paper's own system" | "human performance" | "unclear",
  "why": "<one sentence, quoting the caption or column that decided it>"}}"""


# Rows that carry the baseline flag but no caption (`score_cell` was never recorded for them)
# give the question above nothing to read. What is left when the caption is gone is the table
# line itself and the name of the system the paper proposes. That is thinner evidence and the
# answer is allowed to say so.
P_NOCAP = """This row is from the paper that DEFINES the benchmark "{bench}". Is it something the
paper compared against, or something the paper built?

  the row is:          {label}
  the line it came from: {quote}
  the paper proposes:  {system}

No table caption was recorded for this row, so judge from the row's own name against the name of
the system the paper proposes. A paper reports its own system under several backbones and under
ablated settings, so `X (GPT-4o)`, `X_auto (GPT-4o)` and `X-lite` are all the paper's own system
when the paper proposes X. A row naming a DIFFERENT system, a plain model, or human performance is
not.

Do not guess from the score. Answer "unclear" if the name alone does not settle it.

Reply with JSON only:
{{"kind": "baseline" | "the paper's own system" | "human performance" | "unclear",
  "why": "<one sentence naming what in the row label decided it>"}}"""


def classify(bench, system, row):
    if not row.get("score_cell"):
        q = str(row.get("score_evidence_quote") or "")[:200]
        ck = _ck("blclass_nocap", BL_VERSION, bench, str(row.get("method")), q)
        got = cache_get(ck)
        if got is None:
            try:
                got = jparse(llm(P_NOCAP.format(bench=bench[:70], label=row.get("method"),
                                                quote=q or "-", system=str(system)[:60]))) or {}
            except Exception:
                return None
            if got.get("kind"):
                cache_put(ck, got)
        return got
    c = row.get("score_cell") or {}
    cols = ", ".join(f"{x.get('header')}={x.get('value')}" for x in (c.get("columns") or [])[:8])
    ck = _ck("blclass", BL_VERSION, bench, str(row.get("method")),
             hashlib.sha1((str(c.get("caption")) + cols).encode()).hexdigest()[:12])
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(bench=bench[:70], caption=str(c.get("caption"))[:200],
                                      group=c.get("row_group") or "-",
                                      label=c.get("row_label") or row.get("method"),
                                      cols=cols[:300], system=str(system)[:60]))) or {}
        except Exception:
            return None
        if got.get("kind"):
            cache_put(ck, got)
    return got


def main():
    apply = "--apply" in sys.argv
    jobs, carried = [], []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        own = next((r.get("method") for r in (d.get("leaderboard") or [])
                    if r.get("from_defining_paper") and not r.get("defining_paper_baseline")), None)
        # Free first. The same system name judged once in the same paper is the same system in
        # every row of that paper (a table can appear twice under two metrics). Only carried when
        # the earlier judgements agree.
        seen = {}
        for r in (d.get("leaderboard") or []):
            k = r.get("defining_paper_row_kind")
            if k and r.get("method"):
                seen.setdefault(str(r["method"]).strip().lower(), set()).add(k)
        for r in (d.get("leaderboard") or []):
            if r.get("defining_paper_row_kind"):
                continue
            v = seen.get(str(r.get("method") or "").strip().lower())
            if v and len(v) == 1:
                carried.append((f, d, r, list(v)[0]))

        for r in (d.get("leaderboard") or []):
            if r.get("defining_paper_row_kind") or any(r is c[2] for c in carried):
                continue
            if not (r.get("score_cell") or r.get("score_evidence_quote")):
                continue
            # Both directions. Asking only "is this flagged row really a baseline" can never reach
            # a row that was never flagged: rows from defining papers that carry no
            # `defining_paper_row_kind` were never judged either way. A check that only re-examines
            # its own positives cannot find what it missed.
            if r.get("defining_paper_baseline"):
                jobs.append((f, d, r, own))
            elif (r.get("from_defining_paper") and not r.get("is_human_performance")
                  and r.get("defining_paper_row_kind") is None):
                jobs.append((f, d, r, own))
    n = len(jobs)
    print(f"{len(carried)} rows carried from a same-named row judged earlier in the same paper")
    print(f"{n} rows to ask about "
          f"(flagged as baseline, or never judged either way)")
    print(f"estimate ${n*800/1e6*0.75 + n*90/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return
    config.require_endpoint()
    config.api_key()

    from collections import Counter
    stat = Counter(); moved = []; files = {}

    def settle(d, r, k, why):
        # A row already established as human performance is not up for reclassification. The judge
        # reads the caption, and a caption that describes what the table is about says nothing
        # about a row labelled `Human Performance` sitting in it. A field that contradicts another
        # field would be a wrong answer for a reader who trusts it.
        if r.get("is_human_performance") and k != "human performance":
            r["defining_paper_row_kind"] = "human performance"
            r["defining_paper_row_why"] = "already recorded as human performance; judge said " + str(k)
            return
        r["defining_paper_row_kind"] = k
        r["defining_paper_row_why"] = why
        if k == "the paper's own system":
            # It stops being part of the reference frame. Only the banding changes; the number
            # and every verdict on it stay exactly as they were.
            r["defining_paper_baseline"] = False
            r["defining_paper_system_variant"] = True
            moved.append((d["benchmark"][:24], str(r.get("method"))[:18],
                          str(r.get("score"))[:10], str(why)[:60]))
        elif k == "human performance":
            r["is_human_performance"] = True

    for f, d, r, k in carried:
        stat["carried: " + k] += 1
        settle(d, r, k, "same name judged elsewhere in this paper")
        files[f] = d
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(classify, d["benchmark"], own, r): (f, d, r)
                for f, d, r, own in jobs}
        for fu in as_completed(futs):
            f, d, r = futs[fu]
            try:
                o = fu.result() or {}
            except Exception:
                stat["error"] += 1; continue
            k = o.get("kind")
            stat[k or "no answer"] += 1
            settle(d, r, k, o.get("why"))
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:26} {v}")
    print(f"\nmoved out of the baseline band ({len(moved)}):")
    for x in moved[:16]:
        print(f"   {x[0]:26}{x[1]:20}{x[2]:>10}  {x[3]}")
    cost = usage[0] / 1e6 * 0.75 + usage[1] / 1e6 * 4.5
    print(f"\ntokens in/out {usage[0]}/{usage[1]} | ${cost:.2f}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["baseline_kind_version"] = BL_VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"written to {len(files)} records")
    else:
        print("dry run; pass --apply to write")


if __name__ == "__main__":
    main()
