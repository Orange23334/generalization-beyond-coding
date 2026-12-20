#!/usr/bin/env python3
"""One benchmark, one table, and the answer to whether it has a usable comparator.

The record is an evidence store -- every row carries its quotes, its binding, its attribution
verdict and what a probe found in its repository. It is not something to read, and not something
to sort directly: the rows that were judged unusable sit in it alongside the rest, each with its
flag.

So the rule for "can this row be used" lives here, in the thing that renders, and nowhere else. It
is a column, not a stored field: computed at render time from the current rule, so it cannot go
stale, and needing no version stamp and no consistency test to keep it honest.

Refuted rows stay on the table with their reason shown. A benchmark's evaluation history is part of
what the reader came for, and a row that silently disappears teaches nothing -- whereas
"94.15, refuted: this number is Spider2-snow's" tells you both what was claimed and why it is out.

Scores are grouped by metric, because a table that ranks an F1 against an execution accuracy is
not a leaderboard.

    python render_leaderboard.py OSWorld
    python render_leaderboard.py --all

`--markdown` is accepted and does not change the output.
"""
import os, re, sys, json, glob
from collections import Counter, defaultdict

import config

D = config.D
if not os.path.isdir(f"{D}/_v3_audit"):
    raise SystemExit(f"no audit records under {D}/_v3_audit — set AUDIT_ROOT. Refusing to "
                     f"write an empty result that looks like a successful run.")


def status(x):
    """clean | unverified | refuted, with the reason. The single definition of usable."""
    if not x.get("score"):
        return "refuted", "no score"
    av = x.get("attribution_verdict")
    if av and av != "ok":
        note = (x.get("attribution_note") or "").strip()
        return "refuted", f"attribution: {av}" + (f" -- {note[:70]}" if note else "")
    # An unrun check is not a passed check. A missing judgment is its own state, not a favourable
    # one.
    if av is None:
        return "unverified", "attribution never checked for this row"
    if (x.get("citation_anchor") or {}).get("matches_defining") is False:
        return "refuted", "citation anchors to a different paper"
    # The paper does not evaluate on this benchmark. This is a completed check that came back
    # negative, not a check that could not be completed -- so it refutes instead of leaving the
    # row unverified. The typical case is a number from the paper's own results table, recorded
    # against a benchmark that appears in one sentence of its related work.
    if x.get("benchmark_never_named"):
        return "refuted", "the paper never names this benchmark anywhere"
    if x.get("mention_only_in_related_work"):
        return "refuted", ("the paper names this benchmark only in related work or in "
                           "commented-out source -- it does not evaluate on it")
    if x.get("benchmark_binding_verified") is False:
        # A row taken from the benchmark's OWN defining paper is bound to it by the paper's
        # identity, not by a sentence: its results table does not repeat the benchmark's name in
        # every line and has no reason to. The guard against a defining paper's OTHER tables is
        # attribution, so this only applies once attribution has passed.
        if not (x.get("from_defining_paper") and x.get("attribution_verdict") == "ok"):
            return "unverified", "no quote ties this number to this benchmark"
    if x.get("score_verified") is False:
        return "unverified", "score quote did not check out"
    # A name that is a LaTeX macro is not a system. Every other gate asks about the NUMBER and
    # none asks whether the thing holding it has a name. The row is not refuted -- the score is
    # real, the paper is real -- but it cannot be read as a result until the macro is resolved.
    if x.get("method_name_is_real_system") is False and not x.get("is_human_performance"):
        return "unverified", "method name is not a system name (unresolved macro or a table label)"
    return "clean", ""


def band(x):
    """Which band a row belongs to. The cut is WHO REPORTED THE NUMBER, not what role the number
    played in the paper that reported it.

      ceiling    human performance. `BIRD`'s 92.96 is what people score, not a system to beat, and
                 sorting it into the same column as GPT-4 makes the benchmark look solved.
      defining   every row from the paper that defines the benchmark -- its own system AND the
                 baselines it ran. One paper, one block. Splitting it in two put the same paper's
                 work under two headings and read as two independent sources; which of its rows is
                 its own system is a per-row fact and is marked on the row.
      other      a paper that is not the defining paper, reporting a result on this benchmark.
                 This is the band the project is about: an independent measurement.

    Independence is the question this table exists to answer, so it is the question the bands
    answer: rows of the benchmark's own authors must never read as independent corroboration.
    """
    if x.get("is_human_performance"):
        return "ceiling"
    kind = str(x.get("defining_paper_row_kind") or "").strip().lower()
    from_def = bool(x.get("from_defining_paper") or x.get("defining_paper_baseline"))
    if not from_def:
        return "other"
    _ = kind
    # Inside the defining paper, the judged kind outranks the flag. `defining_paper_baseline` is
    # set in bulk -- everything the paper scores other than its headline row -- which sweeps up its
    # own system under a second backbone. `defining_paper_row_kind` is a per-row verdict with a
    # quoted reason behind it, so it is read first and the flag is the fallback.
    return "defining"


def defining_role(x):
    """Within the defining paper's block: its own system, or something it compared against."""
    kind = str(x.get("defining_paper_row_kind") or "").strip().lower()
    if kind == "the paper's own system":
        return "own"
    if kind == "baseline":
        return "ran"
    return "ran" if x.get("defining_paper_baseline") else "own"


BAND_ORDER = {"ceiling": 0, "other": 1, "defining": 2}


def method_kind(x):
    """What KIND of thing produced this number.

    The type classifier is asked to sort systems -- model, single agent, multi agent -- and a human
    is not on that list, so it picks one anyway. `Human` is not a model, and a table saying so
    beside a row labelled `Human` would contradict itself.

    `is_human_performance` is an established fact with its own evidence, so it decides, the same
    way it decides the band. Read here rather than fixed in the records because it is a reading of
    two fields that already exist, and a reading does not go stale.
    """
    if x.get("is_human_performance"):
        return "human"
    return x.get("method_type_verified") or x.get("method_type")


def caveats(x):
    """What a reader must know about this number before putting it beside another. Facts, not a
    verdict.

    A subset is not a disqualification. A system evaluated on part of a benchmark can be measured
    against -- the coding agent is run on the same part. What it cannot do is sit in a ranking
    beside full-set numbers without saying so, so the fact is named prominently.

    A changed protocol is different in kind. When a paper removes the benchmark's questions and
    answers and scores open-ended claims with an LLM judge, no run of the coding agent reproduces
    that comparison, because the task itself was replaced. That one disqualifies.

    Returns (list_of_caveats, disqualifying_reason_or_empty).
    """
    notes, hard = [], ""
    if x.get("full_set") is False:
        notes.append(("subset", "measured on a subset, not the full evaluation set"))
    if x.get("changed_protocol"):
        notes.append(("protocol changed", "the paper altered the benchmark's own evaluation "
                                          "protocol"))
        hard = "the paper altered the benchmark's own evaluation protocol"
    if x.get("row_group_mismatch"):
        notes.append(("aggregate row", f"this row belongs to {x.get('row_group')}, "
                                       f"not to this benchmark"))
        hard = f"the table row belongs to {x.get('row_group')}, not this benchmark"
    return notes, hard


def comparability(x):
    """Kept for callers that want the old two-value answer: (ok, reason)."""
    _notes, hard = caveats(x)
    return (not hard), hard


def independence(x, record=None):
    """How far this opponent stands from the benchmark. A caveat, not a disqualification.

    Who reported a number decides how much the NUMBER is worth; whether a multi-agent system
    exists with code that runs decides whether there is an opponent to measure against. A system
    reported only by the paper that defines the benchmark is still an opponent, and the
    comparison has to be read knowing that the benchmark and the system came from the same group.
    That is what this returns, instead of deciding on the reader's behalf.

    Returns (level, note): "independent", "author_reported", or "same_authors".
    """
    if record and record.get("legitimacy") == "single_paper_evalset":
        return "same_authors", ("the benchmark and this system come from the same paper; no one "
                                "else has reported on the set")
    if x.get("from_defining_paper") or x.get("defining_paper_baseline") \
            or x.get("defining_paper_system_variant"):
        return "author_reported", "reported by the paper that defines this benchmark"
    if x.get("comparison_type") == "author_reported_only":
        return "author_reported", "reported by the paper proposing it, not reproduced here"
    return "independent", ""


def is_comparator(x, record=None):
    """A row usable as a multi-agent opponent: judged multi-agent, comparable, and its code was
    found to run. How independent that opponent is from the benchmark is reported by
    `independence` and shown beside it -- it qualifies the comparison, it does not cancel it."""
    st, _ = status(x)
    ok, _why = comparability(x)
    return (st == "clean" and ok
            and method_kind(x) == "multi_agent"
            and x.get("repro_repo_verdict") == "R2"
            and x.get("method_name_is_real_system") is not False)


def comparator_class(x, record=None):
    """`'mas'` | `'sas'` | None -- which kind of opponent this row is, or none at all.

    The same four gates as `is_comparator`, which this generalises: the row is clean, the
    comparison is like-for-like, its code was found to run, and it names a system that can be
    looked up. What differs is the last step: a single-agent system that beats a frontier model
    is an opponent too.

    Reported as a class rather than a boolean because the two answer different questions: a
    multi-agent comparator is what this audit exists to find, and a single-agent one still bounds
    what scaffolding buys.
    """
    st, _ = status(x)
    ok, _why = comparability(x)
    if not (st == "clean" and ok
            and x.get("repro_repo_verdict") == "R2"
            and x.get("method_name_is_real_system") is not False):
        return None
    return {"multi_agent": "mas", "single_agent": "sas"}.get(method_kind(x))


def num(s):
    # `[\d.]+` matches a bare "." -- a score string of "N/A." or a stray period parsed as a number
    # and raised ValueError out of a sort key. Require at least one digit, and tolerate the
    # trailing period that ends a sentence.
    m = re.search(r'-?\d+(?:\.\d+)?', str(s) or "")
    return float(m.group()) if m else None


# A paper writes the same measure a dozen ways. Matching the spelled-out name alone would make
# `Acc` a different metric from `accuracy` and `EX` a different metric from `execution accuracy`.
# Aliases match on word boundaries -- the `ex` inside `index` is not a metric. Order matters: the
# longest and most specific reading wins, so `execution accuracy` is never read as bare `accuracy`.
_METRIC_ALIASES = [
    ("execution accuracy", ("execution accuracy", "exec accuracy", "ex", "exec")),
    ("success rate",       ("success rate", "sr", "task success", "completion rate")),
    ("exact match",        ("exact match", "em")),
    ("accuracy",           ("accuracy", "acc", "accy")),
    ("f1",                 ("f1", "f 1", "f1 score", "micro f1", "macro f1")),
    ("pass",               ("pass", "pass 1", "pass k")),
    ("recall",             ("recall",)),
    ("auc",                ("auc", "auroc", "roc auc", "auc roc", "au roc", "roc")),
    ("reward",             ("reward",)),
    ("score",              ("score",)),
]


_TEX_METRIC = re.compile(r'\\(?:mathcal|mathrm|mathbf|mathit|textbf|textit|text|hat|bm|sf|mbox|'
                         r'operatorname|star|frac|cdot|times|rightarrow|le|ge|sim|pm|approx)\b')


def metric_key(x):
    # A string the metric audit found is not a measure does not get to be a heading (`average
    # performance is` is the middle of a sentence). Such a row reports a number whose metric was
    # never captured, and that is what `unspecified` means.
    if x.get("metric_usable") is False:
        return "unspecified"
    # The audited canonical form, so `Exact Match (EM) accuracy`, `EM` and `exact-match` are one
    # group rather than three. It must share a word with the string it renamed, which is checked
    # where it is written.
    # The metric name comes off a LaTeX header, and its macros are not part of the measure's name.
    # `\mathcal{V}^s` keyed as `mathcal v s`, which is a heading no reader can act on.
    t = _TEX_METRIC.sub(' ', str(x.get("metric_display") or x.get("metric") or "unspecified"))
    t = " " + " ".join(re.sub(r'[^a-z0-9 ]', ' ', t.lower()).split()) + " "
    for canon, aliases in _METRIC_ALIASES:
        if any(f" {a} " in t for a in aliases):
            return canon
    return t.strip()[:22] or "unspecified"


# Which of those are RATES -- a fraction of a whole, so 0.456 and 45.6 are the same number written
# two ways and one of them has to be converted before they can be ranked together. Everything else
# (RMSE, MAE, a rank, a latency, a token count) carries its own units and must never be rescaled.
RATE_METRICS = {"execution accuracy", "success rate", "accuracy", "exact match", "f1",
                "pass", "recall", "auc"}



def code_note(r):
    """What the Code column says, in words.

    `unusable_method_name` covers five different situations: a DESCRIPTION where a name should be
    ("feedback learning loop with critic models"), a bare model, `Ours`, somebody else's method
    with a modification, and an unresolved LaTeX macro. The note says which one it is.
    """
    # Before any of the verdicts, because none of them is a question worth asking about a person.
    if method_kind(r) == "human":
        return "n/a (human performance)"
    v, u = r.get("repro_repo_verdict"), r.get("repro_repo_url")
    if v in ("R2", "R1"):
        cov = r.get("repro_repo_coverage")
        return f"{v}" + (f" ({cov})" if cov else "") + (f" {u}" if u else "")
    if v == "R0":
        return "R0 no working code"
    if v == "unknown":
        return "code not established"
    if v == "unusable_method_name":
        why = str(r.get("repro_repo_why") or "")
        for frag, txt in (("bare_model_name", "a model, not a harness"),
                          ("description_not_a_name", "the name field holds a description"),
                          ("self_reference_not_a_name", "named only `Ours`"),
                          ("hedged_third_party_method", "somebody else's method, modified"),
                          ("latex_macro_unresolved", "unresolved macro in the name")):
            if frag in why:
                return f"no repo to look for \u2014 {txt}"
        return "no repo to look for \u2014 not a system name"
    return ("n/a (plain model)"
            if method_kind(r) == "model"
            else "not checked")


def render(d, md=False):
    lb = d.get("leaderboard") or []
    name = d["benchmark"]
    bar = "=" * 78
    out = [bar, name[:78], bar]
    out.append(f"{d.get('n_citers', '?')} citing papers | {d.get('n_tests_on_it', '?')} evaluate on it "
               f"| {len(lb)} extracted rows | extractor {(d.get('provenance') or {}).get('extract_version')}")

    bands = Counter(band(x) for x in lb)
    if bands["defining"] or bands["ceiling"]:
        _own = sum(1 for x in lb if band(x) == "defining" and defining_role(x) == "own")
        out.append(f"defining paper contributes {bands['defining']} row(s), "
                   f"{_own} of them its own system"
                   + (f", plus {bands['ceiling']} human-performance row(s)" if bands["ceiling"] else "")
                   + f"; {bands['other']} row(s) come from other papers")
    types = Counter(method_kind(x) for x in lb)
    sts = Counter(status(x)[0] for x in lb)
    out.append(f"types: " + ", ".join(f"{k}={v}" for k, v in types.most_common() if k)
               + f"   |   rows: " + ", ".join(f"{k}={v}" for k, v in sts.most_common()))

    comps = [x for x in lb if is_comparator(x, d)]
    out.append("")
    if comps:
        out.append(f">>> {len(comps)} usable multi-agent comparator(s): "
                   + ", ".join(str(x.get("method"))[:26] for x in comps))
    else:
        ma = [x for x in lb if method_kind(x) == "multi_agent"]
        out.append(f">>> NO usable multi-agent comparator "
                   f"({len(ma)} multi-agent row(s), none with verified evidence and running code)")

    by_metric = defaultdict(list)
    for x in lb:
        by_metric[metric_key(x)].append(x)

    out.append("    * = usable comparator | R2 = code found and runs | R1 = partial "
               "| a URL is shown only when the repo was accepted as this method's")
    for mk, rows in sorted(by_metric.items(), key=lambda t: -len(t[1])):
        clean = [r for r in rows if status(r)[0] == "clean"]
        if not clean and len(rows) < 3:
            continue
        out.append("")
        out.append(f"-- metric: {mk}   ({len(rows)} rows) " + "-" * max(0, 46 - len(mk)))
        out.append(f"  {'status':11}{'type':13}{'method':26}{'score':>10}  {'ag':>3} code / why not")
        # Bands are printed apart, because ranking them together answers the wrong question. The
        # ceiling first (it is the scale), then the methods (who is winning), then the reference
        # frame the benchmark shipped with.
        rows = sorted(rows, key=lambda r: (BAND_ORDER[band(r)],
                                           status(r)[0] != "clean",
                                           status(r)[0] != "unverified",
                                           -(num(r.get("score")) or -1e9)))
        shown, last_band = 0, None
        for r in rows:
            if shown >= 14 and band(r) != "ceiling":
                break
            if band(r) != last_band:
                last_band = band(r)
                out.append({"ceiling": "  -- human performance (a ceiling, not a competitor)",
                            "other": "  -- reported by other papers",
                            "defining": "  -- from the paper that defines this benchmark"}[last_band])
            shown += 1
            st, why = status(r)
            t = method_kind(r) or "?"
            mark = "*" if is_comparator(r, d) else " "
            # The verdict travels with the URL. A bare repository link would make an R1 row --
            # "only minimal coverage of the method" -- read as confirmed code.
            notes, hard = caveats(r)
            if st != "clean":
                tail = why
            elif hard:
                tail = hard
            elif notes:
                tail = "; ".join(n for n, _ in notes) + " | " + code_note(r)
            else:
                tail = code_note(r)
            ob = r.get("on_official_board") or {}
            if ob:
                # A number the benchmark's own host also publishes is corroborated; one it
                # contradicts is the most informative thing on the row. Neither is silent.
                tail = (f"board #{ob['rank']} agrees" if ob.get("agrees") else
                        f"board #{ob['rank']} says {ob.get('board_score')}" if ob.get("agrees") is False
                        else f"board: {len(ob.get('configurations') or [])} configs, not compared"
                        if ob.get("configurations") else "on board, not comparable") + " | " + tail
            out.append(f" {mark}{st:11}{t:13}{str(r.get('method'))[:25]:26}"
                       f"{str(r.get('score'))[:10]:>10}  {str(r.get('n_agents') or '-'):>3} {tail[:52]}")
        if len(rows) > shown:
            out.append(f"   ... {len(rows) - shown} more")

    for b in (d.get("leaderboard_official") or []):
        kind = b.get("board_kind") or "?"
        out.append("")
        out.append(f"-- {kind} leaderboard ({b['n_rows']} entries, read {b['retrieved_at'][:10]}) ---")
        out.append(f"   {b['url'][:74]}")
        if kind != "official":
            out.append(f"   published by {str(b.get('publisher_is') or b.get('published_by'))[:60]}")
        # Every entry is STORED -- a board is a live page, and a truncated capture cannot be
        # recovered later. Only the display is cut, and the cut is stated.
        ent = sorted(b["entries"], key=lambda e: -(num(e.get("primary_score")) or -1e9))
        only = [e for e in ent if not e.get("matched_paper_row")]
        out.append(f"   {len(only)} of {len(ent)} entries appear in NO paper in this record -- "
                   f"systems the citation sweep cannot see")
        for e in ent[:10]:
            note = ""
            if e.get("matched_paper_row"):
                a = e.get("agrees_with_paper")
                note = (f"= paper {e['matched_paper_row'][:22]}" if a else
                        f"!= paper {e['matched_paper_row'][:18]} {e.get('matched_paper_score')}"
                        if a is False else f"~ paper {e['matched_paper_row'][:20]} (not compared)")
            out.append(f"   {str(e.get('primary_score'))[:8]:>8}  {str(e.get('system'))[:34]:36}{note[:34]}")
        if len(ent) > 10:
            out.append(f"   ... {len(ent) - 10} more (all stored in the record)")
        out.append("   (no paper text behind these, so no quote to verify and no repository checked)")
    return "\n".join(out)


def main():
    md = "--markdown" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    hits = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not (d.get("leaderboard") or []):
            continue
        if "--all" in sys.argv or (args and any(a.lower() in d["benchmark"].lower() for a in args)):
            hits.append(d)
    if not hits:
        print("usage: render_leaderboard.py <benchmark substring> | --all")
        return
    for d in hits:
        print(render(d, md))
        print()


if __name__ == "__main__":
    main()
