#!/usr/bin/env python3
"""Pick the column that reports this benchmark's own metric, from the cell already recorded.

A results row is several numbers under several column headers, and which one is this benchmark's
score is a question the extraction pass was in no position to answer: it reads one citing paper at
a time and does not know what the benchmark is scored on. That is derived elsewhere, from the
defining paper's own baseline table. So the model chooses among `ES / DV / Claims / HQ` with nothing
to go on but which cell the paper has bolded, and picks the bolded one.

This asks the question with both halves present -- the benchmark's metric, and every column of the
row with its group, name and direction -- and it does not re-read the paper: `score_cell` is
already in the record, put there mechanically from the stored quote. A structured list of a dozen
columns is a far smaller thing to be wrong about than three thousand words of LaTeX.

Two outputs, and the second matters as much as the first:

    the column reporting this benchmark's metric, if one does -- the number that belongs on the
    leaderboard's axis

    whether the row's other metrics are the PAPER'S OWN inventions. `S_sel`, `S_edge` and `S_TDGG`
    in Graphia's table are composites that paper defines and normalises; `ROUGE-L` and `BERTScore`
    beside them are not. A paper-defined composite can never be compared against anything, and
    showing it without saying so invites exactly that comparison -- `S_edge = 1.0000` reads as a
    perfect score rather than as the top of the paper's own scale.

Nothing is dropped. A row with no column on the benchmark's axis keeps its number, is marked
`off_metric`, and carries its other metrics for display.

    python align_score_column.py --estimate
    python align_score_column.py --apply
"""
import os, re, sys, json, glob, collections, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm

litellm.drop_params = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_leaderboard import status, metric_key                        # noqa: E402
import config                                                            # noqa: E402

litellm.drop_params = True
D = config.D
ALIGN_VERSION = "ac1"
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]
NUMERIC = re.compile(r'[-+]?\d+(?:\.\d+)?\s*%?$')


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


def llm(prompt, maxtok=400):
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


P = """A results row from a paper's table. Which column, if any, reports the benchmark's own metric?

  benchmark:            {bench}
  its own metric:       {metric}
  the table is of:      {caption}
  the row's group:      {group}
  the row is:           {label}

Columns (index | column group | header | direction | value):
{cols}

FIRST: which column reports the SAME measure as the benchmark's own metric? Names differ and still
mean the same thing -- `EX` and `Execution Accuracy`, `SR` and `Success rate`, `R@100` and
`Recall@100`. Names look alike and mean different things -- `Dev` and `Test` are splits, `node F1`
and `edge F1` are different quantities, and a column named `Avg` is a mean over several datasets,
not this one's score.

SECOND: which of the columns are metrics this PAPER invented, rather than measures the field uses?
Graphia's table has `ROUGE-L` and `BERTScore`, which anyone can compute, beside `S_sel`, `S_edge`
and `S_TDGG`, which are composites that paper defines and normalises to its own best result. A
paper-defined score cannot be compared with anything, and `S_edge = 1.0000` shown plainly reads as
perfection rather than as the top of that paper's own scale.

Answer null for `column` if no column reports the benchmark's metric. Do not stretch a resemblance.

Reply with JSON only:
{{"column": <index> or null,
  "paper_defined_columns": [<indices>],
  "why": "<one sentence naming the header that decided it>"}}"""


def align(bench, metric, cell):
    cols = cell.get("columns") or []
    listing = "\n".join(
        f"  {x['index']} | {x.get('group') or '-'} | {x.get('header') or '-'} | "
        f"{x.get('direction') or '-'} | {str(x.get('value'))[:24]}" for x in cols)
    ck = _ck("aligncol", ALIGN_VERSION, bench, str(metric),
             hashlib.sha1(listing.encode()).hexdigest()[:12])
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(bench=bench[:80], metric=str(metric)[:60],
                                      caption=str(cell.get("caption"))[:130],
                                      group=cell.get("row_group") or "-",
                                      label=cell.get("row_label") or "-",
                                      cols=listing[:2200]))) or {}
        except Exception:
            return None
        if "column" in got:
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
    return (c.most_common(1)[0][0], next((r.get("metric") for r in (d.get("leaderboard") or [])
                                          if r.get("metric") and metric_key(r) == c.most_common(1)[0][0]), None)) \
        if c else (None, None)


# Metric names that name no measure. A benchmark whose own metric is one of these has no axis for
# a row to be off, so `on_benchmark_axis: false` on such a row asserts nothing and reads on the
# page as a defect found.
VACUOUS = {"", "score", "scores", "unspecified", "not established", "performance", "result",
           "results", "metric", "value", "n/a", "none", "unknown"}


def _mnorm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


def _mtoks(s):
    return [t for t in re.split(r'[^a-z0-9]+', str(s or "").lower()) if t]


def _same_measure(row_metric, bench_metric):
    """`accuracy (%)` is `accuracy`. `f1-macro` is not `f1`, and `semantic` is not `em`.

    Substring containment on the squashed strings would make `em` a match for `semantic` and `f1`
    a match for `f1-macro` -- two different measures. Matching on whole tokens, and requiring the
    row to add nothing that narrows the measure, keeps the ones that are the same thing written
    differently and drops the ones that are not.
    """
    a, b = _mtoks(row_metric), _mtoks(bench_metric)
    if not a or not b:
        return False
    NOISE = {"score", "scores", "the", "overall", "avg", "average", "percent", "pct", "value"}
    a2 = [t for t in a if t not in NOISE and not re.fullmatch(r'\d+|%', t)]
    b2 = [t for t in b if t not in NOISE and not re.fullmatch(r'\d+|%', t)]
    return bool(a2) and bool(b2) and set(a2) == set(b2)


def _watchlist():
    """The same benchmark notes `make_ui_data.main()` reads, so the axis is the page's axis."""
    try:
        w = json.load(open(f"{D}/_website_data.json"))
    except Exception:
        return {}
    rows = w if isinstance(w, list) else (w.get("benchmarks") or w.get("rows") or [])
    out = {}
    for x in rows:
        if isinstance(x, dict) and x.get("benchmark"):
            out[x["benchmark"]] = x
    return out


_WATCH = None


def clear_vacuous_axis(files_out):
    """Withdraw the off-axis flag where it cannot be true, or where the row itself contradicts it.

    The flag says: the table this number came from has no column on this benchmark's metric. That
    is a real finding when it holds. It cannot be a finding in two cases:

      - the benchmark's own metric is `unspecified` or `score`, so there is no axis to be off
      - the row's own `metric` field IS the benchmark's metric -- the row says it is on the axis
        and the flag says the table has no such column, and both cannot be right

    The second case is a judge that answered "no column" about a table that has one. Neither is
    re-judged here: a flag that contradicts a field already on the row is withdrawn, not replaced,
    and the row keeps its number and its status either way.
    """
    global _WATCH
    if _WATCH is None:
        _WATCH = _watchlist()
    stat = collections.Counter()
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        # The metric the PAGE shows, not this file's own derivation. A reader compares the row
        # against what is printed under "its own metric", so that is the axis the flag has to be
        # judged against -- and `make_ui_data.primary_metric` is the richer of the two, preferring
        # the defining paper's rows and its stated headline metric over a corpus majority.
        try:
            from make_ui_data import primary_metric as shown_primary
            # WITH the watchlist. `make_ui_data.main()` builds it from `_website_data.json` and
            # passes it; calling without it can decide a withdrawal against a metric the page
            # does not show.
            pname, _src = shown_primary(d, _WATCH.get(d.get("benchmark")))
            pk = pname
        except Exception:
            pk, pname = primary_metric(d)
        pm = _mnorm(pname or pk)
        touched = False
        for r in d.get("leaderboard") or []:
            # Rows already withdrawn are re-decided, not skipped: when the rule changes, a
            # withdrawal that no longer holds has to be put back, or the corrections only ever
            # run in one direction.
            redo = r.get("on_benchmark_axis_withdrawn") is not None
            if r.get("on_benchmark_axis") is not False and not redo:
                continue
            rm, gk = _mnorm(r.get("metric")), _mnorm(metric_key(r))
            why = kind = None
            if not pm or _mnorm(pname or pk) in {_mnorm(v) for v in VACUOUS}:
                kind = "the benchmark has no established metric to be off"
                why = (f"this benchmark's own metric is not established"
                       f"{' (' + str(pname or pk) + ')' if (pname or pk) else ''}, so there is no "
                       f"axis for this number to be off")
            elif rm and (rm == pm or _same_measure(r.get("metric"), pname or pk)):
                kind = "the row's own metric IS this benchmark's metric"
                why = (f"this row reports {r.get('metric')!r}, which is this benchmark's own "
                       f"measure — the row contradicts the flag, so the flag is withdrawn")
            elif gk and gk == pm:
                kind = "the row's metric group IS this benchmark's metric"
                why = (f"this row groups under {metric_key(r)!r}, this benchmark's own measure")
            if not why:
                if redo:
                    # It was withdrawn under the old rule and does not qualify under this one.
                    r["on_benchmark_axis"] = r.pop("on_benchmark_axis_was", False)
                    r.pop("on_benchmark_axis_withdrawn", None)
                    stat["withdrawn under the old rule; put back"] += 1
                    touched = True
                continue
            if redo and r.get("on_benchmark_axis") is None:
                stat[kind + " (already withdrawn; still holds)"] += 1
                continue
            r["on_benchmark_axis_was"] = False
            r["on_benchmark_axis"] = None
            r["on_benchmark_axis_withdrawn"] = why
            stat[kind] += 1
            touched = True
        if touched:
            files_out[f] = d
    return stat


def main():
    apply = "--apply" in sys.argv
    jobs = []
    files = {}
    vstat = clear_vacuous_axis(files)
    print("off-axis flags withdrawn because they cannot be findings:")
    for k, v in vstat.most_common():
        print(f"   {k:64} {v}")
    print(f"   {'total':64} {sum(vstat.values())}\n")
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        pk, pname = primary_metric(d)
        if not pk:
            continue
        for i, r in enumerate(d.get("leaderboard") or []):
            if not r.get("score") or r.get("defining_paper_baseline"):
                continue
            if r.get("on_benchmark_axis_withdrawn"):
                # `clear_vacuous_axis` above just withdrew this flag, on grounds the judge cannot
                # improve on -- the row's own metric field, or a benchmark with no metric at all.
                # Without this the job loop re-loads the record from disk, re-judges the row, and
                # `files[f] = d` writes a copy in which the withdrawal never happened.
                continue
            if status(r)[0] != "clean":
                continue
            c = r.get("score_cell")
            if not c:
                continue
            nums = [x for x in c["columns"] if NUMERIC.match(str(x.get("value") or "").strip())]
            if len(nums) <= 2:
                continue
            jobs.append((f, d, i, r, pname or pk))
    n = len(jobs)
    print(f"{n} rows with more than two numeric columns and a clean status")
    print(f"estimate ${n*900/1e6*0.75 + n*140/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        # The withdrawals above cost nothing and are not part of what is being estimated. Skipping
        # them here would mean `--estimate --apply` silently dropped work already done.
        if apply:
            for f, d in files.items():
                json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
            print(f"withdrawals written to {len(files)} records")
        return

    # Stop here when no endpoint or key is configured: inside the worker threads a failed call is
    # caught and would be recorded as "no column on this axis".
    config.require_endpoint()
    config.api_key()

    from collections import Counter
    stat = Counter(); moved = []

    def one(job):
        f, d, i, r, pm = job
        o = align(d["benchmark"], pm, r["score_cell"]) or {}
        return (f, d, i, r, pm, o)

    with ThreadPoolExecutor(max_workers=12) as ex:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            try:
                f, d, i, r, pm, o = fu.result()
            except Exception:
                stat["error"] += 1; continue
            cols = {x["index"]: x for x in r["score_cell"]["columns"]}
            pdc = [cols[j] for j in (o.get("paper_defined_columns") or []) if j in cols]
            r["paper_defined_metrics"] = [{"header": x.get("header"), "value": x.get("value"),
                                           "group": x.get("group")} for x in pdc]
            r["other_metrics"] = [{"header": x.get("header"), "value": x.get("value"),
                                   "group": x.get("group"), "direction": x.get("direction"),
                                   "paper_defined": x["index"] in (o.get("paper_defined_columns") or [])}
                                  for x in r["score_cell"]["columns"]
                                  if NUMERIC.match(str(x.get("value") or "").strip())]
            r["metric_alignment_why"] = o.get("why")
            r["metric_alignment_version"] = ALIGN_VERSION
            # The model is asked for one column index and sometimes answers with a list -- a table
            # that reports the benchmark under two headings has two right answers. Take the first
            # usable one rather than crashing the run on the type.
            ci = o.get("column")
            if isinstance(ci, list):
                ci = next((x for x in ci if isinstance(x, int) and x in cols), None)
            if not isinstance(ci, int):
                ci = None
            if ci is None or ci not in cols:
                r["on_benchmark_axis"] = False
                stat["no_column_on_this_axis"] += 1
            else:
                r["on_benchmark_axis"] = True
                r["score_column"] = cols[ci].get("header")
                r["score_column_direction"] = cols[ci].get("direction")
                v = str(cols[ci].get("value") or "").strip()
                cur = re.search(r'-?\d+(?:\.\d+)?', str(r.get("score")) or "")
                if NUMERIC.match(v) and cur and cur.group() not in v:
                    stat["column_moved"] += 1
                    moved.append((d["benchmark"][:24], str(r.get("method"))[:20],
                                  str(r.get("score"))[:10], v[:10], str(cols[ci].get("header"))[:16]))
                    # The score is NOT overwritten with the column the aligner prefers, and the
                    # attribution verdict earned against the stored number is not dropped: the
                    # aligner can point into another benchmark's column, onto a model name, onto
                    # a decoding setting or onto a header that happens to be numeric.
                    #
                    # A disagreement between the extracted number and the aligner's column is
                    # evidence that ONE of them is wrong, and no evidence of which. Record it,
                    # show it, rewrite nothing, discard no verdict.
                    r["column_disagreement"] = {"extracted": r.get("score"), "column_value": v,
                                                "column_header": cols[ci].get("header")}
                else:
                    stat["column_confirmed"] += 1
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:26} {v}")
    print(f"\nrows whose number moved to the benchmark's own column ({len(moved)}):")
    for x in moved[:16]:
        print(f"   {x[0]:26}{x[1]:22}{x[2]:>10} -> {x[3]:>10} [{x[4]}]")
    cost = usage[0] / 1e6 * 0.75 + usage[1] / 1e6 * 4.5
    print(f"\ntokens in/out {usage[0]}/{usage[1]} | ${cost:.2f}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["metric_alignment_version"] = ALIGN_VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"written to {len(files)} records")
    else:
        print("dry run; pass --apply to write")


if __name__ == "__main__":
    main()
