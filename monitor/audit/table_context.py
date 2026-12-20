#!/usr/bin/env python3
r"""Recover the coordinates of a number that was quoted out of a LaTeX table.

Most extracted scores come from tables, and the stored evidence is usually a single row with no
header. A bare row cannot answer either of the two questions that decide whether the number is
usable:

    which column is this?   A header such as `Rank` can appear several times in one table, once
                            under each column GROUP, and only the group tells them apart. `Rank`
                            is also a column where lower is better, so a row sorted without its
                            direction puts the winner last.

    which group is this?    A row under `\multirow{5}{*}{Overall}` is the aggregate over several
                            benchmarks, not the score on one of them, and every other gate passes
                            it: the number is in the quote, the quote is in the paper, the paper
                            is about the benchmark.

Neither question is put to a model. The quote is already required to be an exact line from the
source, so its position is known, and everything else -- the enclosing tabular, the header rows
between \toprule and \midrule, the nearest group label above it, the direction arrows -- is
derivable. Asking a model for a header it could instead invent would put a guess where a lookup
belongs.

Group labels come in two shapes and both are common:

    \multirow{5}{*}{BLADE} & Raw agent & ...     the label is a cell on the group's first row
    \multicolumn{13}{c}{\textbf{Weibo Tech}} \\  the label is a full-width separator row

Reading only one of them silently attributes a row to the previous group.
"""
import re

_CMD = re.compile(r'\\(?:textbf|textit|mathrm|mathbf|emph|textsc|texttt|underline|makecell\[[a-z]\]|makecell|'
                  r'sigstars|metricpad|scriptsize|small|footnotesize|bf|it)\s*')
_ARROW_UP = re.compile(r'\\uparrow|↑')
_ARROW_DOWN = re.compile(r'\\downarrow|↓')


# Two-argument colour commands: the value is the LAST group. Dropping only the command name
# would glue the colour to the number (`\colorbox{lightgreen}{52}` would read `lightgreen52`).
_COLOR2 = re.compile(r'\\(?:colorbox|textcolor|fcolorbox)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}\s*\{')
_COLOR1 = re.compile(r'\\(?:cellcolor|rowcolor|columncolor)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}')
_SPACE = re.compile(r'\\(?:rule|hspace|vspace|addlinespace|kern|phantom)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}')


def _drop_wrapper(s, pat):
    """Remove a command that wraps its value, keeping the value."""
    while True:
        m = pat.search(s)
        if not m:
            return s
        depth, i = 1, m.end()
        while i < len(s) and depth:
            if s[i] == '{': depth += 1
            elif s[i] == '}': depth -= 1
            i += 1
        s = s[:m.start()] + s[m.end():i - 1] + s[i:]


def _clean(s):
    r"""Strip LaTeX formatting so a header reads as its name. Never changes which characters
    carry meaning -- `R@100-Easy` stays `R@100-Easy`."""
    s = str(s or '')
    s = _COLOR1.sub(' ', s)
    s = _SPACE.sub(' ', s)
    s = _drop_wrapper(s, _COLOR2)
    s = _CMD.sub('', s)
    s = re.sub(r'\\(?:citep|cite|citet|footnote|label|ref)\s*\{[^}]*\}', '', s)
    s = s.replace('\\\\', ' ').replace('$', '').replace('\\uparrow', '').replace('\\downarrow', '')
    s = re.sub(r'\\[a-zA-Z]+', '', s)
    s = re.sub(r'[{}]', '', s)
    return re.sub(r'\s+', ' ', s).strip(' &|')


def _split_cells(line):
    r"""Split a LaTeX row on unescaped `&`."""
    out, cur, i = [], '', 0
    while i < len(line):
        c = line[i]
        if c == '\\' and i + 1 < len(line):
            cur += line[i:i + 2]; i += 2; continue
        if c == '&':
            out.append(cur); cur = ''; i += 1; continue
        cur += c; i += 1
    out.append(cur)
    return out


def _expand_multicolumn(cells):
    r"""A `\multicolumn{n}{c}{Label}` cell spans n columns. Repeat the label so header rows line up
    with the data row below them -- without this, a two-level header is off by however many spans
    precede it, and every column name is attributed to the wrong column."""
    out = []
    for c in cells:
        m = re.search(r'\\multicolumn\s*\{\s*(\d+)\s*\}\s*\{[^}]*\}\s*\{(.*)\}\s*$', c.strip(), re.S)
        if m:
            n, lab = int(m.group(1)), _clean(m.group(2))
            out.extend([lab] * max(n, 1))
        else:
            out.append(_clean(c))
    return out


def _tabular_around(body, pos):
    r"""The \begin{tabular}...\end{tabular} block containing this position, plus its caption."""
    starts = [m.start() for m in re.finditer(r'\\begin\{tabular\*?\}', body) if m.start() <= pos]
    if not starts:
        return None
    s = starts[-1]
    m = re.search(r'\\end\{tabular\*?\}', body[s:])
    e = s + (m.end() if m else 4000)
    if pos > e:
        return None
    # The caption can sit on either side of the tabular, and taking only the one BEFORE it hands
    # a table the previous table's caption.
    #
    # The enclosing `\begin{table}` is the unit that owns a caption, so the search runs inside it,
    # and a caption AFTER the tabular is preferred: `\begin{table}\begin{tabular}...\end{tabular}
    # \caption{}\end{table}` is the more common of the two orders.
    tb = body.rfind("\\begin{table", 0, s)
    te = body.find("\\end{table", e)
    lo = max(tb, s - 2500) if tb >= 0 else max(0, s - 2500)
    hi = (te if te >= 0 else e + 2500)
    after = re.findall(r'\\caption\{(.{0,300})', body[e:hi], re.S)
    before = re.findall(r'\\caption\{(.{0,300})', body[lo:s], re.S)
    cap = (after[0] if after else (before[-1] if before else None))
    return {"start": s, "end": e, "block": body[s:e],
            "caption": _clean(cap) if cap else None,
            "caption_side": "after" if after else ("before" if before else None)}


def _header_rows(block):
    r"""Every row between \toprule (or the tabular's start) and the first \midrule."""
    m = re.search(r'\\toprule', block)
    a = m.end() if m else re.search(r'\}', block).end()
    m2 = re.search(r'\\midrule|\\hline', block[a:])
    seg = block[a:a + (m2.start() if m2 else 600)]
    rows = [r for r in re.split(r'\\\\', seg) if r.strip()]
    # Both forms are kept: the cleaned name to read, and the raw cell to test for the direction
    # arrow. `_clean` removes `\uparrow` along with every other command, so a direction read after
    # cleaning would always be None.
    out = []
    for r in rows:
        if '&' not in r:
            continue
        raw = _split_cells(r)
        out.append({"clean": _expand_multicolumn(raw), "raw": _expand_multicolumn_raw(raw)})
    return out


def _expand_multicolumn_raw(cells):
    r"""Same spans as `_expand_multicolumn`, without cleaning, so arrows survive."""
    out = []
    for c in cells:
        m = re.search(r'\\multicolumn\s*\{\s*(\d+)\s*\}\s*\{[^}]*\}\s*\{(.*)\}\s*$', c.strip(), re.S)
        if m:
            out.extend([m.group(2)] * max(int(m.group(1)), 1))
        else:
            out.append(c)
    return out


def _group_label(block, off):
    r"""The row group this offset falls in: the nearest `\multirow` cell or full-width
    `\multicolumn` separator above it.

    Only the BODY is searched. A two-line header is written with the same two commands -- a
    `\multirow{2}{*}{Model}` for the stub and `\multicolumn{4}{c}{Task: Code Completion}` for a
    column group -- so a search over the whole block would return header cells as row groups.
    """
    m = re.search(r'\\midrule|\\hline', block)
    body_start = m.end() if m else 0
    if off <= body_start:
        return None
    before = block[body_start:off]
    cands = []
    for m in re.finditer(r'\\multirow\s*\{\s*\d+\s*\}\s*\{[^}]*\}\s*\{', before):
        depth, i = 1, m.end()
        while i < len(before) and depth:
            if before[i] == '{': depth += 1
            elif before[i] == '}': depth -= 1
            i += 1
        cands.append((m.start(), _clean(before[m.end():i - 1])))
    for m in re.finditer(r'\\multicolumn\s*\{\s*(\d+)\s*\}\s*\{[^}]*\}\s*\{(.{0,120}?)\}\s*\\\\', before, re.S):
        # A separator row spans the whole table; a 1- or 2-column span is a header cell, not a group.
        if int(m.group(1)) >= 3:
            cands.append((m.start(), _clean(m.group(2))))
    if not cands:
        return None
    return max(cands, key=lambda x: x[0])[1] or None


def _locate_by_numbers(body, q):
    r"""Find the source row by its sequence of numbers when the quoted string does not match.

    The stored quote is not always verbatim even though the prompt demands it: a source row
    reading `\textbf{3.09} $\pm$ \textbf{0.76}` can be recorded as `$3.09 \pm 0.76$`. The evidence
    gate accepts that -- `quote_in` has span fallbacks -- so a locator that requires an exact
    string would find nothing precisely on the rows that most need their coordinates checked. The
    numbers themselves are not rewritten, and a run of three or more of them in order is a
    fingerprint.
    """
    nums = re.findall(r'\d+\.\d+|\b\d{2,}\b', q)
    if len(nums) < 3:
        return None
    best = None
    for m in re.finditer(re.escape(nums[0]), body):
        window = body[m.start():m.start() + 500]
        if all(n in window for n in nums[1:4]):
            # prefer a window that also ends a row
            best = m.start()
            if '\\\\' in window[:300]:
                return best
    return best


def cell_context(body, quote):
    r"""Where in its table did this quoted row come from?

    Returns the caption, the column headers (outer group + inner name + direction), the row's group
    label, and every cell of the row paired with its column. `None` when the quote is not a table
    row in this source -- prose scores exist and are not forced into a shape they do not have.
    """
    if not body or not quote:
        return None
    q = re.sub(r'\s+', ' ', quote).strip()
    pos = body.find(q[:80]) if len(q) >= 80 else body.find(q)
    if pos < 0:
        pos = _locate_by_numbers(body, q)
    if pos is None or pos < 0:
        return None
    tab = _tabular_around(body, pos)
    if not tab:
        return None
    off = pos - tab["start"]
    heads_all = _header_rows(tab["block"])
    heads = [h["clean"] for h in heads_all]
    heads_raw = [h["raw"] for h in heads_all]
    cells = [_clean(c) for c in _split_cells(q)]
    cols = []
    for i, v in enumerate(cells):
        outer = heads[0][i] if heads and i < len(heads[0]) else None
        inner = heads[-1][i] if len(heads) > 1 and i < len(heads[-1]) else None
        raw_head = " ".join(x for x in (outer, inner) if x)
        d = None
        src_head = ""
        for h in heads_raw:
            if i < len(h):
                src_head += str(h[i]) + " "
        if _ARROW_DOWN.search(src_head) or "↓" in src_head:
            d = "lower_is_better"
        elif _ARROW_UP.search(src_head) or "↑" in src_head:
            d = "higher_is_better"
        cols.append({"index": i, "group": outer, "header": inner or outer,
                     "direction": d, "value": v})
    return {"caption": tab["caption"], "row_group": _group_label(tab["block"], off),
            "row_label": cells[0] if cells else None,
            "n_header_rows": len(heads), "columns": cols}
