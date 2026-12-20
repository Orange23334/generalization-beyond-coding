#!/usr/bin/env python3
"""Read each benchmark's PRIMARY metric out of the paper that defines it.

Ranking a leaderboard on whichever metric the most citing papers happen to report is a popularity
vote, and it answers a different question from the one that matters: a benchmark's primary metric
is a property of the benchmark, declared by its authors. A defining paper may lead with
image-similarity metrics while a crowd of later papers report an aggregate "score"; the vote would
pick that, and rows measured on the benchmark's own headline metric would be relegated to a column
nobody ranks on. A vote can also change which metric is in play between two reports, so that a
change of ruler reads as a change of leader.

One STRONG call per benchmark over the defining paper, with the sentence that declares the metric
quoted and checked against the text. Rows on other metrics are not discarded -- they become
secondary series, reported beside the primary one rather than mixed into it.
"""
import os, re, sys, json, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
D = config.D
sys.path.insert(0, str(config.HERE))
from fulltext_lib import fulltext, window_around, strip_preamble       # noqa: E402
from _audit_t1_v3 import quote_in                                     # noqa: E402

OUT = f"{D}/_v3_audit"
BASE = config.BASE
STRONG = config.MODEL
KEYS = config.api_keys()
VERSION = "pm3"   # pm3: read the evaluation section, not the most prose-like window    # pm2: every declared metric, not only the headline one

P = """Benchmark: "{bench}"
This is the paper that DEFINES it.

PAPER TEXT (around its evaluation/metric description):
{body}

List EVERY metric this paper defines or reports for its own benchmark, and say which one leads.

A benchmark is not one number. MagicBrush reports L1, CLIP-I, DINO and CLIP-T together; a
tool-agent benchmark may report success rate alongside cost and turn count. Recording only the
headline one discards measurements the authors considered part of the evaluation, and a later
result reported on one of the others then looks like it is off-topic.

Order them as the paper presents them, most prominent first. `is_headline` marks the one a
leaderboard would rank on -- there may be no single such metric, and saying so is a valid answer.

Direction matters as much as the name: a metric where lower is better ranks the opposite way, and
getting it backwards makes the worst result look like the best.

Return ONLY JSON:
{{"metrics": [                          // every metric the paper reports for this benchmark
    {{"name": string,                   // as the paper writes it
      "quote": string,                  // EXACT sentence from the text above that defines/reports it
      "higher_is_better": bool,
      "is_headline": bool,
      "scale": "0-1|0-100|unbounded|unknown"}}
  ],
  "no_single_headline": bool,           // true when the paper leads with several co-equal metrics
  "confidence": number}}"""


def llm(prompt):
    last = None
    for k in KEYS * 3:
        try:
            return litellm.completion(model=STRONG, api_key=k, api_base=BASE, timeout=180,
                                      messages=[{"role": "user", "content": prompt}],
                                      max_tokens=2600).choices[0].message.content
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"LLM failed: {last[:150]}")


# Headings under which a paper states what it measures. Ordered: a dedicated metrics section beats
# a general experiments section, which beats the evaluation-flavoured appendix.
_EVAL_SEC = [re.compile(r'\\(?:sub)*section\*?\{[^}]*\b(metric|measure)', re.I),
             re.compile(r'\\(?:sub)*section\*?\{[^}]*\b(evaluation setup|experiment(?:al)? setup|'
                        r'evaluation protocol|quantitative evaluation)', re.I),
             re.compile(r'\\(?:sub)*section\*?\{[^}]*\b(experiment|evaluation)', re.I)]


def eval_window(txt, width=13000):
    """The section where a paper says what it measures, not the passage with the most prose.

    `window_around` scores candidate windows by how sentence-like they look and subtracts for
    backslashes -- built to skip a LaTeX preamble, and in doing so it skips the evaluation section
    too, because that is where the tables are. It can settle on the introduction, whose one
    relevant sentence names categories of metric ("edit quality, consistency, and diversity"), not
    metrics.

    So: find the evaluation section by its heading and read from there, falling back to
    `window_around` only when no such heading exists.
    """
    body = strip_preamble(txt) or txt or ""
    for pat in _EVAL_SEC:
        m = pat.search(body)
        if m:
            return body[m.start(): m.start() + width]
    return window_around(txt, "metric", width)


def one(d):
    ax = d.get("arxiv")
    txt = fulltext(ax) if ax else None
    if not txt:
        return d["benchmark"], {"primary_metric": None, "why": "no full text for the defining paper"}
    body = eval_window(txt)
    o, err = None, ""
    for _try in range(3):
        # Verbatim quotes carry braces, backslashes and quote marks, so a reply that fails to parse
        # is a formatting accident rather than a fact about the paper -- retry instead of recording
        # "this benchmark declares no metrics".
        try:
            o = json.loads(re.search(r'\{.*\}', llm(P.format(bench=d["benchmark"], body=body)), re.S).group(0))
            break
        except Exception as e:
            err = str(e)[:80]
    if o is None:
        return d["benchmark"], {"primary_metric": None, "why": f"parse/LLM failure x3: {err}"}
    mets = [m for m in (o.get("metrics") or []) if isinstance(m, dict) and m.get("name")]
    for m in mets:
        m["quote_verified"] = quote_in(m.get("quote"), txt)
    o["metrics"] = mets
    head = [m for m in mets if m.get("is_headline") and m.get("quote_verified")]
    # The headline metric, kept as its own field so the ranking code has one thing to read. When
    # the paper leads with several, the first verified metric stands in and `no_single_headline`
    # records that the choice was ours, not the authors'.
    o["primary_metric"] = (head or [m for m in mets if m.get("quote_verified")] or [{}])[0].get("name")
    o["higher_is_better"] = (head or [m for m in mets if m.get("quote_verified")] or [{}])[0].get("higher_is_better", True)
    o["co_primary"] = [m["name"] for m in mets if m.get("name") != o.get("primary_metric")]
    o["quote_verified"] = bool(o.get("primary_metric"))
    o["n_metrics"] = len(mets)
    o["n_metrics_verified"] = sum(1 for m in mets if m.get("quote_verified"))
    o["version"] = VERSION
    o["defining_paper"] = d.get("resolved_paper")
    return d["benchmark"], o


def main():
    only_evidenced = "--evidenced" in sys.argv
    recs = []
    for f in glob.glob(f"{OUT}/*.json"):
        try: d = json.load(open(f))
        except Exception: continue
        if not d.get("arxiv"):
            continue
        lb = d.get("leaderboard") or []
        if only_evidenced and not (lb and "citation_anchor" in lb[0]):
            continue
        recs.append(d)
    path = f"{D}/_primary_metric.json"
    have = json.load(open(path)) if os.path.exists(path) else {}
    todo = [d for d in recs if have.get(d["benchmark"], {}).get("version") != VERSION]
    print(f"{len(recs)} benchmarks, {len(todo)} to read\n")
    if todo:
        config.require_endpoint(); config.api_key()
    n_ok = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(one, d) for d in todo]):
            b, o = fut.result(); have[b] = o
            if o.get("primary_metric"):
                n_ok += 1
                print(f"  {b[:34]:36} {str(o['primary_metric'])[:24]:26} "
                      f"{'↑' if o.get('higher_is_better') else '↓'} "
                      f"{o.get('n_metrics',0)} metrics / {o.get('n_metrics_verified',0)} with a verified quote"
                      f"{' [no single headline metric]' if o.get('no_single_headline') else ''}")
            else:
                print(f"  {b[:38]:40} -- {o.get('why','')[:50]}")
    json.dump(have, open(path, "w"), indent=1, ensure_ascii=False)
    q = sum(1 for v in have.values() if v.get("quote_verified"))
    print(f"\n{n_ok}/{len(todo)} read; {q}/{len(have)} have a quote that checks out")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
