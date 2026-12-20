#!/usr/bin/env python3
r"""Which of a benchmark's metric strings name the SAME measure, judged once per benchmark.

`metric_key()` groups by normalising the metric STRING -- lowercase, strip punctuation, truncate.
It gets `AUROC` / `ROC AUC` / `Test AUC` / `mean AUROC` right because those look alike, and it
gets everything else wrong in both directions:

  split apart   one measure arrives under several spellings -- `Mean overall steering scores`,
                `AxBench steering score`, `Steering Score` and `steering score`; `HM` and
                `held-out harmonic mean (HMean)` -- and each spelling becomes its own group,
                although the quotes say plainly that they are one measure (*"we adopt the Steering
                Score metric introduced in AxBench"*).

  merged wrongly `Behavioral Alignment Score`, `Concept score`, `Language Steering Score` and
                `AxBench steering score` all normalise to `score` and share a tab. They are a
                vision-language metric, a COMPONENT of AxBench's harmonic mean, another
                benchmark's metric, and AxBench's own total. Ranking them against each other is
                meaningless.

  said nothing  rows whose metric is `unspecified` or a bare `score` are sorted into buckets that
                name no measure at all.

The evidence is already on the record: many rows carry a `metric_quote`, and `_primary_metric.json`
holds the metric table of each benchmark's own paper, with a verified sentence per metric.

So this asks ONE question per benchmark, not per row -- the grouping cannot be decided a row at a
time, because "is this the same measure as that one" needs both of them in view. Input is the
paper's own metric table plus every distinct metric string on the benchmark with a representative
quote; output is a grouping, with each group tied to one of the paper's metrics or explicitly
marked as somebody else's.

Writes `metric_group` and `metric_group_why` per row. `metric` is NOT touched, so the raw string
stays readable beside the grouped tab and this is reversible by deleting the added fields.

    python group_metrics.py                 # dry run
    python group_metrics.py --apply
    python group_metrics.py --apply --only=AxBench
"""
import collections, glob, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import litellm
import config

D = config.D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LLMC = f"{D}/_llm_cache"
VERSION = "mgrp7"  # part of the cache key; stored on each row as `metric_group_version`

from verify_method_type import MINI, BASE, GW, cache_get, cache_put, jparse   # noqa: E402

STRONG = config.MODEL
litellm.drop_params = True
_lk = threading.Lock()
_gk = [0]
usage = collections.Counter()

# Above this many distinct strings the grouping is the hard kind -- a wrong merge buries a whole
# measure -- and mini is not enough.
STRONG_ABOVE = 20

P = """Group this benchmark's metric strings by which ones name the SAME measure.

BENCHMARK: {bench}

WHAT ITS OWN PAPER DEFINES AS ITS METRICS:
{paper_metrics}

EVERY METRIC STRING THAT APPEARS ON IT, with how many rows use it and one sentence from the paper
that reported it:

{strings}
{board}

Two strings belong together when they are the same measurement written differently -- `AUROC` and
`ROC AUC`; `HM` and `held-out harmonic mean`; a paper saying it "reuses their evaluation script"
or "adopts the metric introduced in <this benchmark>".

A string that lists SEVERAL measures at once -- `Hits@1, Hits@5, and Mean Reciprocal Rank (MRR)`,
`EM and F1`, `F1 and AUC; for counterfactual generation: concept flip rate` -- is not one measure
and must be its own group with `own_metric: null`. Do not merge it into any of the measures it
names: a row whose score column is one of four cannot be ranked beside rows reporting that measure
alone, and merging it silently asserts which of the four the number is.

They do NOT belong together when:
  * one is a COMPONENT of the other. A concept score that the paper says is averaged into a
    harmonic mean is not that harmonic mean.
  * they point opposite ways. An error or a rate of failure is not the score it is derived from.
  * one belongs to a DIFFERENT benchmark that a paper happened to report alongside this one.
  * one of them is a measure this benchmark does not use at all. A paper may run on this
    benchmark's DATA while measuring something else entirely -- `chaining accuracy` on STaRK's
    knowledge base is not STaRK's retrieval metric -- and that row belongs in its own group with
    `own_metric: null`, never folded into the benchmark's own measures.
  * they merely share a generic word: `score`, `accuracy`, `rate`, `performance` are not measures
    ON THEIR OWN. But if one of them IS a metric the paper defines above, then every spelling of
    that word on this benchmark is that metric: `accuracy`, `Accuracy`, `ACC`, `Acc.` and
    `accuracy (%)` are one group when the paper's metric is accuracy, and only stay apart when it
    is not.

Decide from the sentence, not from the name. Where no sentence says what a string measures, put it
in its own group and mark `own_metric: null` -- an honest singleton beats a guessed merge.

SCALE IS A SEPARATE QUESTION FROM `own_metric`. Whether a number is a proportion does not depend
on whose measure it is: an MRR reported by a paper this benchmark never adopted is still a
proportion. Answer `scale` from what the measure IS, and `own_metric` from whose it is.

For each group also say its SCALE. `rate` means a proportion of something -- an accuracy, an F1, a
success rate, a hit rate, AUROC -- which papers print sometimes as `0.456` and sometimes as `45.6`
or `45.6%`, and which can therefore be carried onto one scale. `other` means the number has its own
units and rescaling it would invent a value: an RMSE, a latency, a token count, a rank, a Kendall
tau that runs -1 to 1, a steering score with no ceiling. When in doubt say `other` -- multiplying a
number by 100 because it looked small is the failure this field exists to prevent.

Also say which of the benchmark's measures the OFFICIAL LEADERBOARD ranks on, if one is listed
above. A board column is often headed with a model or a split rather than a measure -- AxBench's is
`Avg` over four model/layer columns -- and the reader needs to know which of the paper's metrics
that average is of, not just what the header said.

EVERY string above must appear in exactly one group. Refer to them by their [index], not by
retyping them.

Reply with JSON only:
{{"board_column_metric": "<the paper metric the board's ranking column reports, or null>",
  "groups": [
   {{"name": "<the clearest name for this measure, from the paper where possible>",
     "members": [<the [index] numbers, e.g. 0, 3, 7>],
     "own_metric": "<the paper metric it corresponds to, or null if it is not this benchmark's>",
     "scale": "rate" | "other",
     "higher_is_better": true | false | null,
     "why": "<up to 20 words, quoting the deciding fragment where there is one>"}}
 ]}}"""


def _ck(*p):
    import hashlib
    return "mgrp_" + hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]


def llm(prompt, model, maxtok=1800):
    last = None
    for a in range(5):
        with _lk:
            k = GW[_gk[0] % len(GW)]
            _gk[0] += 1
        try:
            r = litellm.completion(model=model, api_key=k, api_base=BASE, timeout=180,
                                   messages=[{"role": "user", "content": prompt}],
                                   max_tokens=maxtok)
            with _lk:
                usage[model + "_in"] += r.usage.prompt_tokens
                usage[model + "_out"] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e)
            time.sleep(min(2 ** a, 20))
    raise RuntimeError(str(last)[:80])


# Two or more KNOWN measure names in one string: `EM and F1`, `Hit@1 / Hit@5 / Recall@20 / MRR`.
# Deliberately not "contains a slash" -- `Accuracy (Acc.)` and `F1-score` are one measure with a
# spelling, and `accuracy (%)` is one measure with a unit.
_MEASURE = (r'accuracy|acc\b|f1|em\b|exact\s*match|recall|precision|mrr|mean\s+reciprocal|'
            r'hit@?\d|hits@?\d|auc|auroc|rouge|bleu|pass@?\d|success\s*rate|ndcg|map\b')


_ABBREV = re.compile(r'\((?:[A-Z][A-Za-z@]*[\d@]*|[A-Z]{1,6}[\d@]*)\)|\(%\)|\(\s*\)')


def _is_composite(name):
    bare = _ABBREV.sub(" ", str(name or ""))
    hits = re.findall(_MEASURE, bare, re.I)
    return len({h.lower().replace(" ", "") for h in hits}) >= 2


def collect(d):
    """(string -> (n_rows, a representative quote)) for one benchmark."""
    out = {}
    for r in d.get("leaderboard") or []:
        m = str(r.get("metric") or "").strip()
        if not m:
            continue
        n, q = out.get(m[:90], (0, None))
        out[m[:90]] = (n + 1, q or (str(r.get("metric_quote") or "").strip() or None))
    return out


def judge(bench, paper_metrics, strings, board=None):
    listing = "\n".join(
        f"  [{i}] {s}   ({n} row{'s' if n != 1 else ''})"
        + (f"\n        quote: {q[:200]}" if q else "\n        quote: (none recorded)")
        for i, (s, (n, q)) in enumerate(sorted(strings.items(), key=lambda x: -x[1][0])))
    pm = "\n".join(f"  - {m.get('name')}"
                   + (" [the paper's HEADLINE metric]" if m.get("is_headline") else "")
                   + (f"\n      \"{str(m.get('quote'))[:160]}\"" if m.get("quote") else "")
                   for m in paper_metrics) or "  (the paper's own metric table was not established)"
    board_txt = ""
    if board:
        board_txt = ("\nTHE OFFICIAL LEADERBOARD, as published by the benchmark's own team:\n"
                     f"  url: {board.get('url')}\n"
                     f"  columns: {', '.join(board.get('columns') or []) or '(none recorded)'}\n"
                     f"  it is ranked on: {board.get('col') or '(not recorded)'}\n")
    model = STRONG if len(strings) > STRONG_ABOVE else MINI
    prompt = P.format(bench=str(bench)[:80], paper_metrics=pm, strings=listing, board=board_txt)
    # Room for one line per string plus the group scaffolding. A fixed budget truncates the reply
    # for a benchmark with many strings, and a truncated grouping looks exactly like a grouping
    # that decided those strings were singletons.
    budget = max(1600, min(9000, 220 * max(1, len(strings) // 4) + 60 * len(strings)))
    ck = _ck(VERSION, model, bench, sorted(strings), (board or {}).get("url"))
    order = [k for k, _ in sorted(strings.items(), key=lambda x: -x[1][0])]
    got = cache_get(ck)
    if got is None:
        got = jparse(llm(prompt, model, maxtok=budget)) or {}
        if got.get("groups"):
            cache_put(ck, got)
    # indices -> the strings they stand for
    for g in (got.get("groups") or []):
        g["members"] = [order[i] for i in (g.get("members") or [])
                        if isinstance(i, int) and 0 <= i < len(order)]
    return got, model


def main():
    apply = "--apply" in sys.argv
    only = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")), None)
    PM = json.load(open(f"{D}/_primary_metric.json"))

    jobs, files = [], {}
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        if only and only.lower() not in str(d.get("benchmark", "")).lower():
            continue
        strings = collect(d)
        if len(strings) < 2:
            continue                      # nothing to group
        files[f] = d
        bl = (d.get("leaderboard_official") or [])
        board = None
        if bl:
            b0 = bl[0]
            ent = b0.get("entries") or []
            board = {"url": b0.get("url"), "columns": b0.get("columns"),
                     "col": (ent[0].get("primary_column") if ent else None)}
        jobs.append((f, d, strings, (PM.get(d.get("benchmark")) or {}).get("metrics") or [], board))
    print(f"  {len(jobs)} benchmark(s) with 2+ distinct metric strings")

    stat, shown, touched = collections.Counter(), [], set()
    config.require_endpoint()
    config.api_key()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(judge, d.get("benchmark"), pm, s, bd): (f, d, s)
                for f, d, s, pm, bd in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            f, d, strings = futs[fu]
            try:
                got, model = fu.result()
            except Exception as e:
                stat[f"call failed: {type(e).__name__}"] += 1
                continue
            groups = got.get("groups") or []
            if not groups:
                stat["no grouping returned"] += 1
                continue
            stat[f"grouped by {model.split('/')[-1]}"] += 1
            # string -> group
            gof = {}
            for g in groups:
                for m in (g.get("members") or []):
                    gof[str(m)[:90]] = g
            hit = 0
            for r in d.get("leaderboard") or []:
                m = str(r.get("metric") or "").strip()[:90]
                g = gof.get(m)
                if not g:
                    continue
                r["metric_group"] = str(g.get("name") or "")[:60]
                r["metric_group_own"] = g.get("own_metric")
                r["metric_group_why"] = str(g.get("why") or "")[:110]
                sc = g.get("scale")
                if not g.get("own_metric") and _is_composite(g.get("name")):
                    sc = "other"
                r["metric_group_scale"] = sc
                r["metric_group_hib"] = g.get("higher_is_better")
                r["metric_group_version"] = VERSION
                hit += 1
            if hit:
                touched.add(f)
            stat["rows grouped"] += hit
            stat["strings left ungrouped"] += len(set(strings) - set(gof))
            bcm = got.get("board_column_metric")
            if bcm and d.get("leaderboard_official"):
                # Which of the benchmark's OWN measures the board ranks on. The crawl records the
                # column header, and a header is often a model or a split (an `Avg` over model
                # columns, for example), which says nothing about what is being measured.
                d["leaderboard_official"][0]["column_metric"] = str(bcm)[:60]
                touched.add(f)
                stat["board's ranking column tied to a paper metric"] += 1
            merged = [g for g in groups if len(g.get("members") or []) > 1]
            if merged and len(shown) < 12:
                g = max(merged, key=lambda x: len(x["members"]))
                shown.append((str(d.get("benchmark"))[:24], str(g.get("name"))[:26],
                              len(g["members"]), str(g.get("why"))[:44]))
            if i % 100 == 0:
                print(f"    {i}/{len(jobs)}", flush=True)

    for k, v in stat.most_common():
        print(f"  {k:34}{v}")
    print("\n  biggest merge per benchmark (strings that turned out to be one measure):")
    for b, n, k, w in shown:
        print(f"    {b:26}{n:28}{k} strings   {w}")
    cost = (usage[MINI + "_in"] / 1e6 * 0.15 + usage[MINI + "_out"] / 1e6 * 0.60
            + usage[STRONG + "_in"] / 1e6 * 1.25 + usage[STRONG + "_out"] / 1e6 * 10.0)
    print(f"\n  mini {usage[MINI+'_in']}/{usage[MINI+'_out']} · "
          f"strong {usage[STRONG+'_in']}/{usage[STRONG+'_out']} | ~${cost:.2f}")

    if apply:
        for f in touched:
            files[f].setdefault("provenance", {})["metric_group_version"] = VERSION
            json.dump(files[f], open(f, "w"), ensure_ascii=False, indent=1)
        print(f"  written to {len(touched)} records")
    else:
        print("  dry run; pass --apply to write")


if __name__ == "__main__":
    main()
