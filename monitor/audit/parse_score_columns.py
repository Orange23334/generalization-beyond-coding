#!/usr/bin/env python3
r"""Recover every column of a table row from the quote already stored, and say which one leads.

The extractor is asked for one "ABSOLUTE headline number" per row, and a table row often carries
several. `\sysname{} (GPT-4o) & 98.50 & 79.80 & 88.2` under `Recall (%) | Precision (%) | F1%` is
one system measured three ways; the prompt offers `score_settings` for the same metric under
different splits and nothing for different metrics on one line, so two of the three are dropped and
which one survives is unstable.

Nothing needs asking again. The header and the numbers are both in the record: the score quote is
the row and `score_cell` holds the header. This reads them, keeps every column, and names the one
that should lead.

Which leads is a rule, not a preference:
  - the benchmark's own metric wins outright when the row reports it
  - among precision / recall / F1, F1 leads -- it is the summary of the other two, and a system can
    reach 98.5 recall by returning everything
  - accuracy or a success rate leads over a component measure
  - otherwise the column the extractor chose stands; there is no reason to overrule it

    python parse_score_columns.py            # dry run: counts what would change
    python parse_score_columns.py --apply
"""
import os, re, sys, json, glob, collections
import config

D = config.D
VERSION = "psc1"

_NUM = re.compile(r'(?<![\w.])(\d+\.?\d*)(?![\w])')
# Ordered: the first pattern that matches a header decides its kind.
_KIND = [
    ("f1",        re.compile(r'\bf1\b|\bf-1\b|\bf\s*score\b|f1\s*%', re.I)),
    ("accuracy",  re.compile(r'\bacc(uracy)?\b|\bem\b|exact\s*match|success\s*rate', re.I)),
    ("recall",    re.compile(r'\brecall\b|\br@\d', re.I)),
    ("precision", re.compile(r'\bprec(ision)?\b|\bp@\d', re.I)),
]
# Lower is better, so it is never the headline for "how good is this system".
_INVERSE = re.compile(r'\berror\b|\bloss\b|\brmse\b|\bmae\b|\blatency\b|\bcost\b|\btime\b', re.I)


def kind(h):
    for k, p in _KIND:
        if p.search(str(h or "")):
            return k
    return None


_FT_CACHE = {}


def _fulltext(aid):
    if aid in _FT_CACHE:
        return _FT_CACHE[aid]
    try:
        t = open(f"{D}/_p2_fulltext/{aid}.txt").read().splitlines()
    except Exception:
        t = []
    if len(_FT_CACHE) > 400:
        _FT_CACHE.clear()
    _FT_CACHE[aid] = t
    return t


_TEX = re.compile(r'\\(?:textbf|underline|textit|emph|mathbf|bf|text|it)\s*\{([^{}]*)\}')
_CMD = re.compile(r'\\[a-zA-Z@]+\s*(?:\{[^{}]*\})?')


def _clean_header(h):
    prev = None
    while prev != h:
        prev = h
        h = _TEX.sub(r'\1', h)
    h = _CMD.sub(' ', h).replace('$', '').replace('\\', ' ')
    h = re.sub(r'\s+', ' ', h).strip(' {}|')
    return re.sub(r'\(\s+', '(', h)


def header_from_source(row):
    r"""The header line above the row, read back out of the paper.

    Many rows carry a quote that is plainly a table line -- `... & 98.50 & 79.80 & 88.2 \\` -- and
    no `score_cell`, so `headers_of` has nothing to align them against. The paper is in the
    full-text cache, the row is in it, and the header is directly above the row.

    Matching is by the numbers, not by the text: the stored quote has already had its macros
    resolved (a system name for the source's `\sysname{}`), so the strings do not match even when
    the line is the right one. The numbers do, and in order.

    The guard against picking up the wrong line is the column count: a header that does not have
    exactly as many cells as the data row is not this row's header, and nothing is recorded.
    """
    aid, q = row.get("arxiv"), str(row.get("score_evidence_quote") or "")
    lines = _fulltext(aid)
    if not lines or "&" not in q:
        return []
    nums = [n for n in _NUM.findall(q) if len(n) > 1]
    if len(nums) < 2:
        return []
    ncols = q.count("&")
    hit = -1
    for i, ln in enumerate(lines):
        if ln.count("&") != ncols:
            continue
        pos, ok = 0, True
        for n in nums:
            j = ln.find(n, pos)
            if j < 0:
                ok = False; break
            pos = j + len(n)
        if ok:
            hit = i; break
    if hit < 0:
        return []
    # Walk up to the nearest line that has the same shape and no numbers of its own. Stop at the
    # table boundary -- a line from the paragraph above is not a header.
    for i in range(hit - 1, max(hit - 30, -1), -1):
        ln = lines[i]
        if re.search(r'\\end\{tabular\}|\\end\{table', ln):
            return []
        if ln.count("&") != ncols:
            if re.search(r'\\begin\{tabular\}|\\begin\{table', ln):
                return []
            continue
        if [n for n in _NUM.findall(ln) if len(n) > 1]:
            continue                      # another data row, keep going up
        hs = [_clean_header(c) for c in ln.split("&")]
        hs = [h for h in hs]
        if sum(1 for h in hs if h) < 2:
            return []
        return hs
    return []


_PURE_NUM = re.compile(r'^\d+(?:\.\d+)?\s*%?$')


def _as_number(v):
    """The number in a cell, but only if the cell is nothing BUT a number.

    That is what separates the label column from the measured ones, and it needs no rule about
    which position the label sits in -- `InsightAgent (Llama 3.3)` is not a number even though it
    contains one.
    """
    v = _clean_header(str(v or ""))
    return v.rstrip("% ").strip() if _PURE_NUM.match(v) else None


# A header naming what the ROW IS, not what it measures. If one of these carries a number the
# alignment has shifted by a column: the label cell took the first measurement's value and every
# column after it is reading one place to the left. `Model = 0.712` and `[1.5pt] Method = 0.7157`
# are the same defect, and neither is caught by uniqueness or by scale.
_LABEL_H = re.compile(r'^(method|model|system|approach|name|agent|framework|baseline|setting|'
                      r'settings|dataset|task|variant|config|configuration|type|backbone|llm|'
                      r'strategy|algorithm)s?$', re.I)

# A header that IS a model name. When a row's columns are headed `GPT-5.1 | Qwen3-235B | ...`,
# they are not metrics -- they are the same system run per backbone, which is the case the
# renderer already folds when the backbones arrive as separate rows. When they arrive as ONE row
# the extractor takes the first cell; the strongest backbone must stand for the system here too,
# as it does under the folding rule.
_MODEL_H = re.compile(
    r'^\s*(gpt|o[134]\b|chatgpt|claude|gemini|palm|llama|qwen|mistral|mixtral|deepseek|phi|yi\b|'
    r'glm|vicuna|falcon|command|grok|nova|kimi|ernie|baichuan|internlm|olmo|gemma|davinci|turbo|'
    r'sonnet|haiku|opus|flash\b|doubao|hunyuan|minimax|step-|'
    # Abbreviated backbone headers: C-3.5S (Claude), Q-235B (Qwen), G-2.5 (Gemini), L-70B
    # (Llama), K2.5 (Kimi), D-V3 (DeepSeek). Letters chosen to miss ROUGE's R-1/R-2 and BLEU's
    # B-4, which are metric names one dash away.
    r'[cqgl]-\d|k\d\.|d-v\d)', re.I)

_JUNK_H = re.compile(r'[=\[\]{}]|^\d|^\d+\s*\*|\brl\)|@\s*\d+\s*pt|^c\d|^\d+c$', re.I)


def f1_identity(pair):
    """Does F1 equal the harmonic mean of the precision and recall on the same row?

    True / False / None (not all three columns present).

    This is the only check here that PROVES the alignment rather than doubting it. F1 = 2PR/(P+R)
    is an identity, so if the three cells were read off the right columns the arithmetic closes,
    and if they were shifted by a column group it does not. Example: 2*79.80*98.50/178.30 = 88.17
    against a printed 88.2 closes; `Prec=0.606 Rec=0.641 F1=0.844` gives 0.622 and does not.
    """
    def one(k):
        m = [v for (h, v) in pair if kind(h) == k]
        return float(m[0]) if len(m) == 1 else None
    try:
        f1, pr, rc = one("f1"), one("precision"), one("recall")
    except Exception:
        return None
    if f1 is None or pr is None or rc is None or pr + rc == 0:
        return None
    hm = 2 * pr * rc / (pr + rc)
    return abs(hm - f1) <= max(0.01 * abs(f1), 0.003 if f1 <= 1.5 else 0.3)


_MC = re.compile(r'\\multicolumn\{(\d+)\}\{[^}]*\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}')


def _toks(x):
    return {w for w in re.split(r'[^a-z0-9]+', str(x).lower()) if len(w) > 2}


def backbone_slice(r, pair, bench, aliases):
    """The columns that belong to THIS benchmark, when one table line spans several.

    A row such as `44.5 & 52.8 & 43.0 | 44.5 & 39.7 & 35.0 | ...` under headers that cycle the
    same three backbone names four times is four benchmarks sharing one line, and
    best-of-all-twelve would take another benchmark's number. The group NAMES are in the
    `\\multicolumn` line above the header, so the slice is chosen by matching the record's own name
    and aliases against them, and only when exactly one group matches.
    """
    hs = [h.strip() for h, _ in pair]
    cyc = None
    for c in range(2, len(hs) // 2 + 1):
        if len(hs) % c == 0 and all(hs[i].lower() == hs[i % c].lower() for i in range(len(hs))):
            cyc = c
            break
    if not cyc:
        return None
    ngroups = len(hs) // cyc
    aid, q = r.get("arxiv"), str(r.get("score_evidence_quote") or "")
    lines = _fulltext(aid)
    if not lines:
        return None
    nums = [n for n in _NUM.findall(q) if len(n) > 1]
    hit = -1
    for i, ln in enumerate(lines):
        pos, ok = 0, bool(nums)
        for n in nums:
            j = ln.find(n, pos)
            if j < 0:
                ok = False; break
            pos = j + len(n)
        if ok:
            hit = i; break
    if hit < 0:
        return None
    # The `\multicolumn` declarations may share one physical line or take one line each. Walk
    # up accumulating until a line without one, then read the run top-down.
    names, run = [], []
    for i in range(hit - 1, max(hit - 40, -1), -1):
        mcs = _MC.findall(lines[i])
        got = [(int(k), _clean_header(t)) for k, t in mcs if _clean_header(t)]
        if got:
            run = got + run          # walking upward, so earlier lines go in front
        elif run:
            break
        if re.search(r'\\begin\{tabular\}|\\begin\{table', lines[i]):
            break
    if len(run) == ngroups and all(k == cyc for k, _ in run):
        names = [t for _, t in run]
    if len(names) != ngroups:
        return None
    want = _toks(bench) | set().union(*[_toks(a) for a in (aliases or [])]) if aliases else _toks(bench)
    matches = [gi for gi, nm in enumerate(names) if _toks(nm) & want]
    if len(matches) != 1:
        return None
    gi = matches[0]
    return pair[gi * cyc:(gi + 1) * cyc], names[gi]


def sound(pair):
    """Whether a parsed row of columns can be believed. Returns (ok, why_not).

    The parse works on a plain table and breaks on a wide one. A table with two column GROUPS --
    `Precision Recall F1 | Precision Recall F1` -- flattens into six cells whose headers repeat, and
    a table with a two-level header hands back the group name where the column name should be. Both
    produce a reading that is confidently wrong.

    Three checks, all free, all mechanical:

      - a repeated header means several column groups were flattened into one row
      - F1 is the harmonic mean of the precision and recall beside it, so it MUST lie between them.
        `Prec=0.606, Rec=0.641, F1=0.844` is arithmetically impossible and proves the misalignment
        without needing to see the paper
      - one scale per row: a row holding both `0.87` and `120.476` is not one table row
    """
    hs = [re.sub(r'[^a-z0-9]', '', h.lower()) for h, _ in pair]
    if len(set(hs)) != len(hs):
        return False, "a header repeats -- several column groups flattened into one row"
    if any(_JUNK_H.search(h) or not h.strip() for h, _ in pair):
        return False, "a header is not a header"
    lab = next((h for h, _ in pair if _LABEL_H.match(h.strip())), None)
    if lab:
        return False, f"the row-label column `{lab}` holds a number \u2014 the columns are shifted"
    try:
        vals = [float(v) for _, v in pair]
    except Exception:
        return False, "a value is not a number"
    if any(v < 0 for v in vals):
        return False, "a negative value"
    big, small = [v for v in vals if v > 1.5], [v for v in vals if v <= 1.5]
    if big and small and max(big) > 100:
        return False, "values are not on one scale"
    if max(vals) > 100 and min(vals) <= 100:
        return False, "a value is out of range for a rate"

    if f1_identity(pair) is False:
        return False, "F1 is not the harmonic mean of the precision and recall beside it"
    return True, ""


def columns_of(row):
    r"""(header, number) for every column of this row, cleanest source first.

    `score_cell` already stores the pair, so it is used first. Aligning HEADERS to NUMBERS found
    anywhere in the quote would read `\sysname{}$_{auto}$ (Llama 3.3)` as a number, record
    `System = 3.3` and shift the reading of every column.

    A cell counts as a column only if it IS a number -- that is what separates the label column
    from the measured ones, and it needs no rule about which position the label is in.
    """
    cell = row.get("score_cell") or {}
    cols = cell.get("columns") or []
    if cols:
        out = []
        for c in cols:
            h, v = _clean_header(c.get("header") or ""), _as_number(c.get("value"))
            if h and v:
                out.append((h, v))
        if len(out) >= 2:
            return out

    hs = [_clean_header(h) for h in headers_of(row)]
    q = str(row.get("score_evidence_quote") or "")
    qcells = [c for c in q.split("&")]
    if len(hs) >= 2 and len(hs) == len(qcells):
        out = [(h, _as_number(v)) for h, v in zip(hs, qcells) if h and _as_number(v)]
        if len(out) >= 2:
            return out
    # Last resort: align from the RIGHT -- the trailing columns are the ones the header describes.
    nums = [n for n in _NUM.findall(q) if len(n) > 1]
    if len(hs) >= 2 and len(nums) >= 2:
        pair = list(zip(hs[-len(nums):], nums[-len(hs):])) if len(hs) != len(nums) \
               else list(zip(hs, nums))
        if len(pair) >= 2:
            return pair
    return []


def headers_of(row):
    cell = row.get("score_cell") or {}
    hs = [c.get("header") for c in (cell.get("columns") or []) if c.get("header")]
    if hs:
        return hs
    # No stored cell: the metric field sometimes carries the whole header line, as
    # "Recall (%) / Precision (%) / F1" or "EM, Tol. Acc., F1".
    m = str(row.get("metric") or "")
    parts = [p.strip() for p in re.split(r'\s*[/,;]\s*|\s+and\s+', m) if p.strip()]
    if len(parts) > 1:
        return parts
    return header_from_source(row)


def _clear_wrong_metric(row, pair, stat):
    """A `wrong_metric` refutation whose premise the column parse has just answered.

    The attribution judge is shown one quoted line and asked whether the recorded number is what
    the row claims it is. On a three-column line it sees `98.50 & 79.80 & 88.2`, cannot tell which
    column 98.50 sits in, and returns `wrong_metric` -- correctly, on the evidence it had. Once the
    columns are named and the F1 identity confirms the naming, that evidence has changed: the
    number is in a column with a header, and the arithmetic says the header is the right one.

    Narrow on purpose. The verdict is only lifted when the identity holds AND the row's score is
    one of the parsed columns; every other `wrong_metric` stands.
    """
    if row.get("attribution_verdict") != "wrong_metric":
        return
    cur = str(row.get("score") or "").strip()
    if not any(str(v).strip() == cur for _, v in pair):
        return
    row["attribution_verdict_was"] = {"verdict": "wrong_metric",
                                      "note": row.get("attribution_note")}
    row["attribution_verdict"] = "ok"
    row["attribution_note"] = ("the column this number sits in is now named from the table header, "
                               "and F1 = 2PR/(P+R) confirms the alignment: "
                               + ", ".join(f"{h}={v}" for h, v in pair))
    stat["  ...and a `wrong_metric` refutation it answers is lifted"] += 1


def main():
    apply = "--apply" in sys.argv
    stat = collections.Counter(); files = {}; moved = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        pm = str(d.get("primary_metric") or "")
        touched = False
        for r in d.get("leaderboard") or []:
            q = str(r.get("score_evidence_quote") or "")
            if "&" not in q:
                stat["quote is not a table row"] += 1; continue
            pair = columns_of(r)
            if len(pair) < 2:
                stat["no header to read the columns against"] += 1; continue
            # Backbone columns before metric columns. "Every header is a model name" is not
            # enough: on a row whose METHOD is itself a model, the columns are the OTHER models'
            # scores from the same table line, and "best backbone" would overwrite the row's own
            # score with another model's. A backbone table exists only when the ROW is a SYSTEM
            # run per model, so:
            #   - the method must be an agent system, not a model and not human performance
            #   - the method's own name must not be one of the headers
            #   - headers must be unique -- one model name repeated five times is one model
            #     across five metrics, misread
            _hs = [h.strip() for h, _ in pair]
            _mk = (r.get("method_type_verified") or r.get("method_type"))
            _cur = _NUM.search(str(r.get("score") or ""))
            _grp = None
            if (len(pair) >= 4 and all(_MODEL_H.match(h) for h in _hs)
                    and len(set(x.lower() for x in _hs)) != len(_hs)):
                sl = backbone_slice(r, pair, d.get("benchmark") or "", d.get("aliases") or [])
                if sl:
                    pair, _grp = sl
                    _hs = [h.strip() for h, _ in pair]
                    stat["backbone columns sliced to this benchmark's group"] += 1
            if (len(pair) >= 2 and all(_MODEL_H.match(h) for h in _hs)
                    and len(set(x.lower() for x in _hs)) == len(_hs)
                    and _mk in ("multi_agent", "single_agent")
                    and not r.get("is_human_performance")
                    and not _MODEL_H.match(str(r.get("method") or "").strip())
                    # A parse whose columns do not even contain the row's own score belongs to a
                    # different line of the table; and a header carrying "(baseline)" is another
                    # METHOD's column sitting on the same row, not a backbone of this one.
                    and _cur and any(v == _cur.group(1) for _, v in pair)
                    and not any("base" in h.lower() for h in _hs)):
                try:
                    vals = [(float(v), h, v) for h, v in pair]
                except Exception:
                    vals = []
                if vals and not _INVERSE.search(str(r.get("metric") or "")):
                    best = max(vals)
                    r["score_backbones"] = [{"backbone": h, "score": v} for h, v in pair]
                    stat["backbone columns recovered"] += 1
                    touched = True
                    cur0 = _NUM.search(str(r.get("score") or ""))
                    if cur0 and best[2] != cur0.group(1):
                        r["score_extractor_took"] = {"score": r.get("score"),
                                                     "metric": r.get("metric")}
                        r["score"] = best[2]
                        r["score_backbone_note"] = (
                            (f"columns for {_grp} only, out of a line spanning several "
                             f"benchmarks; " if _grp else "")
                            + f"best backbone ({best[1]}); the extractor took the first column. "
                            f"The strongest backbone stands for the system, as it does when "
                            f"backbones arrive as separate rows.")
                        stat["  ...and the best backbone now leads"] += 1
                continue

            ok, why = sound(pair)
            if not ok:
                r["score_columns_rejected"] = why
                # And withdraw whatever an earlier, unchecked run left behind. Rejecting a parse
                # and leaving its output on the record would show the reader exactly the reading
                # this stage decided not to trust.
                if r.pop("score_metrics", None) is not None:
                    r.pop("score_lead_disagrees", None)
                    stat["  ...and an earlier unchecked parse withdrawn from the row"] += 1
                    touched = True
                stat["columns parsed but not self-consistent"] += 1
                continue

            cur = None
            sm = _NUM.search(str(r.get("score") or ""))
            if sm:
                cur = sm.group(1)

            if r.get("score_reviewed"):
                # A reviewed score was read from the paper's own table and confirmed by a second
                # reader, with the source line recorded. A pattern that disagrees with it must not
                # overwrite it.
                stat["read off the paper by hand; not overwritten"] += 1
                continue
            if r.get("score_metrics_dropped_why"):
                # An earlier check established from the paper's own words that these column
                # headers are OTHER DATASETS, not other measures of this row. Writing them back as
                # metrics on the next sweep would undo that with no evidence at all.
                stat["headers are datasets, not metrics; left dropped"] += 1
                continue
            r["score_metrics"] = [{"metric": h, "score": v} for h, v in pair]
            stat["columns recovered"] += 1
            touched = True
            # Independent of whether the leading column changes. On a second run the score already
            # IS the leading column, so nothing "moves" -- and a review gated on movement would
            # then never run at all.
            if f1_identity(pair) is True:
                _clear_wrong_metric(r, pair, stat)

            # From here down the question is only WHICH COLUMN LEADS. Recording the other columns
            # is not a judgment and must not be skipped along with the judgment: an early return
            # here would lose every column but one, which is the defect this stage exists to fix.
            cur_kind = kind(r.get("metric")) or kind(r.get("score_column"))
            if pm and cur_kind and cur_kind == kind(pm):
                stat["extractor already took the benchmark's own metric"] += 1
                continue
            # With no primary metric on record there is nothing to defer to, and F1 must not be
            # assumed to outrank what the extractor chose. Exact match and accuracy are headline
            # measures in their own right: moving a row from EM to F1 would be correct about F1
            # summarising precision and recall, and wrong about a benchmark that is read on EM.
            if not pm and cur_kind == "accuracy":
                stat["extractor took accuracy or EM; no primary metric to overrule it"] += 1
                continue

            # Which one leads.
            lead = None
            for h, v in pair:
                if pm and kind(h) and kind(h) == kind(pm):
                    lead = (h, v, "the benchmark's own metric"); break
            if not lead:
                ks = {kind(h) for h, _ in pair}
                if "f1" in ks and ("recall" in ks or "precision" in ks):
                    h, v = next((p for p in pair if kind(p[0]) == "f1"))
                    lead = (h, v, "F1 summarises the precision and recall beside it")
                elif "accuracy" in ks and ks & {"recall", "precision"}:
                    h, v = next((p for p in pair if kind(p[0]) == "accuracy"))
                    lead = (h, v, "accuracy over a component measure")
            close = False
            try:
                a, b = float(lead[1]), float(cur)
                close = abs(a - b) <= max(0.05, abs(b) * 0.005)
            except Exception:
                pass
            proven = kind(lead[0]) == "f1" and f1_identity(pair) is True if lead else False
            if lead and cur and lead[1] != cur and not close and not _INVERSE.search(lead[0]):
                # Recording which column should lead and then displaying a different one would be
                # a judgment that nothing consumes. The rule above is narrow -- the benchmark's own
                # metric, or F1 over the precision and recall beside it -- so it decides what the
                # row shows. The extractor's pick is kept, not overwritten: every other column is
                # on the row too, and the reader can see what moved.
                r["score_lead_disagrees"] = {"extracted": r.get("score"), "should_lead": lead[1],
                                             "column": lead[0], "why": lead[2]}
                stat["the extractor's pick is NOT the leading column"] += 1
                # Only a reading the arithmetic confirms is allowed to change what the row shows.
                # An accuracy column has no identity to check it against, so for those the
                # disagreement is recorded and the extractor's number stands.
                if proven:
                    r["score_extractor_took"] = {"score": r.get("score"), "metric": r.get("metric")}
                    r["score"] = lead[1]
                    r["metric"] = lead[0]
                    r["metric_source"] = "the table header beside this number"
                    r["score_lead_disagrees"]["applied"] = True
                    stat["  ...and the F1 identity confirms the alignment, so it now leads"] += 1
                if len(moved) < 8:
                    moved.append((d["benchmark"][:20], str(r.get("method"))[:16], cur,
                                  f"{lead[1]} ({lead[0]})"[:26], [f"{h}={v}" for h, v in pair][:4]))
        if touched:
            files[f] = d

    for k, v in stat.most_common(): print(f"   {v:6}  {k}")
    print("\nrows where the extractor did not take the leading column:")
    for b, m, cur, sh, cols in moved:
        print(f"   {b:22}{m:18}took {cur:9} should lead {sh:28}{cols}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["score_columns_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
