#!/usr/bin/env python3
"""Read a published leaderboard by parsing its data, not by reading its page to a model.

Stripping a leaderboard page to plain text and asking a model to extract the rows fails on a
client-rendered board: the page contains no standings. They live in a data file (for example
`static/data/<name>.xlsx`) that JavaScript loads at render time and that is referenced once from a
script; stripping tags throws that reference away. The entries lost that way are often systems
without a paper, which the citation sweep cannot see either.

Sorting a column is not a judgment, and asking a model to do it produces a number that looks
sourced and can be wrong. So the extraction chain below is entirely mechanical, ordered by how
reliably each route yields structured rows. A model is called afterwards, by the caller, for the
questions that are genuinely semantic: which column is the score, and what kind of table this is.

A leaderboard is a live page, so a number from one is a fact only together with the date it was
read and a hash of what was read. Both are recorded.
"""
import os, re, io, sys, csv, json, html, hashlib, datetime, urllib.request, urllib.error
from urllib.parse import urljoin
import config

D = config.D
UA = {"User-Agent": "Mozilla/5.0 (compatible; benchmark-audit/1.0)"}
VERSION = "rl1"


def get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _rows_from_xlsx(raw):
    from openpyxl import load_workbook
    ws = load_workbook(io.BytesIO(raw), data_only=True).worksheets[0]
    rows = [[("" if c is None else c) for c in r] for r in ws.iter_rows(values_only=True)]
    return rows[0], rows[1:]


def _rows_from_csv(raw, delim=None):
    txt = raw.decode("utf-8", "ignore")
    d = delim or ("\t" if txt.count("\t") > txt.count(",") else ",")
    r = list(csv.reader(io.StringIO(txt), delimiter=d))
    return (r[0], r[1:]) if r else (None, [])


def _rows_from_json(obj):
    """A leaderboard in JSON is a list of dicts, sometimes nested under a key."""
    if isinstance(obj, dict):
        for k in ("data", "rows", "results", "leaderboard", "entries", "records"):
            if isinstance(obj.get(k), list):
                obj = obj[k]
                break
        else:
            lists = [v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            obj = max(lists, key=len) if lists else None
    if not (isinstance(obj, list) and obj and isinstance(obj[0], dict)):
        return None, []
    cols = list(dict.fromkeys(k for r in obj for k in r))
    return cols, [[r.get(c, "") for c in cols] for r in obj]


# Tables that parse perfectly and mean nothing. A GitHub repo page's file listing is the clearest
# case: four tidy columns ('Name', 'Name', 'Last commit message', 'Last commit date'), dozens of
# rows, and not a result anywhere. Preferring the README is not enough: when a repository has no
# results table at all, the fallback would still return the listing as a leaderboard.
_NOT_A_BOARD = (
    re.compile(r'last\s*commit', re.I),
    re.compile(r'^\s*(name|file|path)\s*$', re.I),
    re.compile(r'commit\s*(message|date|history)', re.I),
)


def _is_board(cols):
    """Reject a header that is navigation furniture rather than results."""
    if not cols:
        return False
    joined = " | ".join(str(c) for c in cols)
    if any(p.search(joined) for p in _NOT_A_BOARD[:1] + _NOT_A_BOARD[2:]):
        return False
    # A listing's header is all labels and no measurement. Requiring one numeric-looking column
    # name is too strict (plenty of boards head their score column "OSWorld"), so this only
    # rejects the specific shape where every column is a file-listing label.
    labels = [str(c).strip().lower() for c in cols if str(c).strip()]
    return not (labels and all(any(p.search(l) for p in _NOT_A_BOARD) for l in labels))


def _rows_from_html_table(txt):
    """The largest <table> on the page, cells only. Enough for a static leaderboard."""
    best = None
    for m in re.finditer(r'<table\b.*?</table>', txt, re.S | re.I):
        t = m.group(0)
        trs = re.findall(r'<tr\b.*?</tr>', t, re.S | re.I)
        if len(trs) < 4:
            continue
        grid = []
        for tr in trs:
            cells = [html.unescape(re.sub(r'<[^>]+>', ' ', c)).strip()
                     for c in re.findall(r'<t[hd]\b.*?</t[hd]>', tr, re.S | re.I)]
            if cells:
                grid.append(cells)
        if grid and _is_board(grid[0]) and (best is None or len(grid) > len(best)):
            best = grid
    return (best[0], best[1:]) if best else (None, [])


def _rows_from_markdown(txt):
    blocks, cur = [], []
    for line in txt.splitlines():
        if line.strip().startswith("|") and line.count("|") >= 3:
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        else:
            if len(cur) >= 4:
                blocks.append(cur)
            cur = []
    if len(cur) >= 4:
        blocks.append(cur)
    if not blocks:
        return None, []
    g = max(blocks, key=len)
    body = [r for r in g[1:] if not re.fullmatch(r'[-: ]+', "".join(r))]
    return g[0], body


# Not anchored on quotes. A page may build the path in JavaScript, with the file name bare in a
# template string, so a pattern requiring surrounding quotes would find nothing.
DATA_LINK = re.compile(r'([A-Za-z0-9_./~:-]*[A-Za-z0-9_-]\.(?:json|csv|tsv|xlsx))', re.I)
# Paths that are build machinery rather than data.
DATA_SKIP = re.compile(r'(package(-lock)?|tsconfig|manifest|\bconfig|composer|bower|'
                       r'response|tailwind|eslint|babel)\.(json|csv|tsv|xlsx)$', re.I)


def extract(url):
    """Return a list of boards, each {columns, rows, route, sha, source}. Mechanical from start to finish."""
    # A GitHub repo page's biggest table is its file listing -- "Name | Last commit message | date"
    # -- which parses cleanly and means nothing. The leaderboard, when a repo has one, is in the
    # README, so go there directly.
    m = re.match(r'https?://github\.com/([^/]+)/([^/#?]+)/?$', url)
    if m:
        for br in ("main", "master"):
            try:
                raw = get(f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/{br}/README.md")
            except Exception:
                continue
            cols, rows = _rows_from_markdown(raw.decode("utf-8", "ignore"))
            if cols and len(rows) >= 3:
                return [{"columns": cols, "rows": rows, "route": "github_readme",
                         "sha": hashlib.sha1(raw).hexdigest()[:16],
                         "source": f"https://github.com/{m.group(1)}/{m.group(2)}/blob/{br}/README.md"}]
    page = get(url)
    txt = page.decode("utf-8", "ignore")
    sha = hashlib.sha1(page).hexdigest()[:16]

    # 1. A data file the page loads. This is the route that matters: a client-rendered board has
    #    its standings here and nowhere in the HTML.
    seen, found = set(), []
    for m in DATA_LINK.finditer(txt):
        # urljoin, not string surgery. Chopping the base at the last slash turns a bare origin
        # ("https://host/") into "https:/" and every relative data path into an unreachable URL.
        href = urljoin(url, m.group(1))
        if href in seen or DATA_SKIP.search(href):
            continue
        seen.add(href)
        try:
            raw = get(href)
        except Exception:
            continue
        try:
            if href.lower().endswith(".xlsx"):
                cols, rows = _rows_from_xlsx(raw)
                route = "linked_xlsx"
            elif href.lower().endswith((".csv", ".tsv")):
                cols, rows = _rows_from_csv(raw)
                route = "linked_csv"
            else:
                cols, rows = _rows_from_json(json.loads(raw.decode("utf-8", "ignore")))
                route = "linked_json"
        except Exception:
            continue
        if cols and len(rows) >= 3:
            found.append({"columns": cols, "rows": rows, "route": route,
                          "sha": hashlib.sha1(raw).hexdigest()[:16], "source": href})
    if found:
        # A page can publish several boards, for example one file of results run by the
        # benchmark's team and one of self-reported results with a different top score. All of
        # them are returned, each named by its file -- which board counts is a decision, not a
        # parse. Files named as verified sort first, then the larger ones.
        found.sort(key=lambda f: (0 if re.search(r'verif', f["source"], re.I) else 1, -len(f["rows"])))
        return found

    # 2. JSON embedded in the page itself.
    for m in re.finditer(r'<script[^>]*type=["\']application/json["\'][^>]*>(.*?)</script>', txt, re.S | re.I):
        try:
            cols, rows = _rows_from_json(json.loads(m.group(1)))
        except Exception:
            continue
        if cols and len(rows) >= 3:
            return [{"columns": cols, "rows": rows, "route": "embedded_json", "sha": sha, "source": url}]

    # 3. A static HTML table.
    cols, rows = _rows_from_html_table(txt)
    if cols and len(rows) >= 3:
        return [{"columns": cols, "rows": rows, "route": "html_table", "sha": sha, "source": url}]

    # 4. A markdown table, for a README served raw.
    cols, rows = _rows_from_markdown(txt)
    if cols and len(rows) >= 3:
        return [{"columns": cols, "rows": rows, "route": "markdown_table", "sha": sha, "source": url}]

    return [{"columns": None, "rows": [], "route": "no_machine_readable_table", "sha": sha, "source": url}]


def main():
    urls = [a for a in sys.argv[1:] if a.startswith("http")]
    if not urls:
        print("usage: read_leaderboard.py <leaderboard-url> [...]"); return
    for u in urls:
        try:
            boards = extract(u)
        except Exception as e:
            print(f"{u}\n  fetch failed: {type(e).__name__}: {str(e)[:90]}\n"); continue
        print(f"{u}   ({len(boards)} board(s))")
        for bd in boards:
            cols, rows, route, sha, src = bd["columns"], bd["rows"], bd["route"], bd["sha"], bd["source"]
            print(f"  route={route}  rows={len(rows)}  sha={sha}")
            print(f"  source={src}")
            if not cols: continue
            print(f"  columns: {[str(c)[:20] for c in cols[:12]]}")
            num = next((i for i, c in enumerate(cols)
                        if re.search(r'success|score|acc|rate|pass', str(c), re.I)), None)
            if num is not None:
                vals = []
                for r in rows:
                    try: vals.append((float(str(r[num]).rstrip('%')), str(r[0])[:34]))
                    except Exception: pass
                vals.sort(reverse=True)
                print(f"  top by '{cols[num]}':")
                for v, n in vals[:4]:
                    print(f"     {v:8.2f}  {n}")
        print(f"  retrieved_at={datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}\n")


if __name__ == "__main__":
    main()
