#!/usr/bin/env python3
"""Bring the official leaderboards into the records, as their own kind of evidence.

Why they are missing. Every row in a record arrives through the citation sweep: somebody wrote a
paper, cited the benchmark, and reported a number. A system that posts to the official leaderboard
and never writes a paper is invisible to that channel by construction -- and such entries are often
the ones at the top of the board.

Why they are kept apart. A leaderboard row and a paper row cannot be checked the same way. There is
no full text, so there is no quote to verify, no citation to anchor, and no way to ask whether the
number belongs to the method. What a leaderboard does give -- and a paper often does not -- is the
benchmark's own team standing behind the number, plus, on the better boards, the sampling regime in
a column of its own. So these land in `leaderboard_official`, never in `leaderboard`, and carry
`source: official_leaderboard` with the URL, the retrieval date and the hash of what was read.
Downstream may use them as a published ceiling; it may not treat them as reproducible comparators,
because nothing here says whether the code exists.

A board is a live page. Two runs a week apart are two different facts, so the retrieval date and
the content hash are stored with every board, and the judgment is cached on the content hash.

    python merge_leaderboards.py                 # show what would land
    python merge_leaderboards.py --apply
"""
import os, re, sys, json, glob, time, hashlib, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_leaderboard import extract                                    # noqa: E402
import litellm                                                          # noqa: E402
import config                                                           # noqa: E402
litellm.drop_params = True

D = config.D
# Two prompts, two version stamps. They change independently; with one stamp for both, every
# change to the judge would repeat the hosted web searches, which would return the same URLs.
SEARCH_VERSION = "b2"  # in the cache key of the board search
JUDGE_VERSION = "b3"  # in the cache key of the board judgment; stored with each board
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_gk = [0]; usage = [0, 0]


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


def llm(prompt, maxtok=900):
    last = None
    for a in range(5):
        k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": prompt}], max_tokens=maxtok)
            usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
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


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


WATCH = {}
try:
    for _x in json.load(open(f"{D}/_website_data.json")):
        WATCH.setdefault(norm(re.split(r'[(（:]', _x["benchmark"])[0]), _x)
except Exception:
    pass

# WHERE the board is, and WHETHER a page is one, are both judgments. String rules get them wrong
# in both directions:
#
#   missed   a board hosted at a URL that is on no watchlist entry cannot be reached by a step
#            that only reorders URLs already recorded.
#   invented a page can parse cleanly into a table that is not a leaderboard: a dataset schema
#            (columns such as nl_statement, formal_statement, src_header), or a two-row figure
#            from a paper.
#
# So: search the open web for the board, then show the parsed columns and sample rows to a model
# and ask what it is looking at. `.github.io in url` is not evidence, and neither is "the HTML
# parsed".
SKIP_HOST = re.compile(r'arxiv\.org|openreview|semanticscholar|doi\.org|aclanthology|'
                       r'proceedings\.|papers\.nips|openaccess\.thecvf', re.I)

FIND_P = """Find the OFFICIAL leaderboard page for the benchmark named "{bench}".

The official leaderboard is the ranked table of submitted systems and their scores, published by
the benchmark's own authors or host -- usually on the benchmark's project site, its GitHub Pages
site, or its host platform's page for it. {hint}

It is NOT: the paper, the dataset card, the GitHub repository's file listing, a blog post, a
"papers with code" style aggregator, or a page that merely mentions the benchmark.

Reply with JSON only:
{{"url": "<the leaderboard page URL>" or null,
  "is_official": true|false,     // false if the only ranked table you can find is a third party's
  "why": "<one sentence: whose page this is and what makes you say it carries the ranking>"}}

If you cannot find a leaderboard, answer {{"url": null, "is_official": false, "why": "..."}}.
Do not guess a URL that you did not open."""

JUDGE_P = """You are shown a table parsed from {url}, a candidate official leaderboard for the
benchmark "{bench}".

Columns: {cols}

First rows:
{rows}

Decide what this table actually is. A ranked list of SYSTEMS with SCORES on this benchmark is a
leaderboard. A dataset schema (columns describing fields of the data, like `question`,
`nl_statement`, `src_header`), a table of dataset statistics, a list of files, or a two-row figure
from a paper is NOT -- these parse just as cleanly and have been stored as leaderboards before.

Then decide WHOSE table it is, which the columns alone cannot tell you -- look at the URL. A table
of systems and scores in some METHOD's own repository (`github.com/<author>/<TheirMethod>`) is that
paper's results table, not this benchmark's leaderboard. It is already in our record through the
paper channel, and admitting it as a leaderboard makes one source look like two. `DDXPlus` was
given a leaderboard at `github.com/MAGIC-AI4Med/DiagGym`, which is DiagGym's repository.

Reply with JSON only:
{{"kind": "official" | "third_party_aggregator" | "method_own_results_table" | "not_a_leaderboard",
  "published_by": "<who hosts this page: the benchmark's own team, a specific other method's
                    authors, an aggregator site, or unclear>",
  "primary_column": "<exact name of the column holding the headline score>" or null,
  "system_column": "<exact name of the column holding the system/model name>" or null,
  "why": "<one sentence naming what in the URL and the columns decided it>"}}

"official" means the benchmark's OWN team publishes this ranking -- its project site, its GitHub
Pages site, or the benchmark's own repository. "third_party_aggregator" means someone else
collected numbers across many systems -- still useful, but the reader must be told whose numbers
these are. "method_own_results_table" means the page belongs to one system being evaluated."""


def find_board_url(bench, w):
    """Ask the open web where this benchmark's official leaderboard is. Cached per benchmark."""
    ck = _ck("boardsearch", SEARCH_VERSION, bench)
    got = cache_get(ck)
    if got is None:
        try:
            from resolve_external import hosted_search
        except Exception:
            return []
        seen = [u for u in (w.get("homepage_or_repo"), w.get("sota_url")) if u]
        hint = (f"The benchmark's homepage or repository is reported as {seen[0]}." if seen else "")
        try:
            text, opened = hosted_search(FIND_P.format(bench=bench, hint=hint), timeout=200)
        except Exception:
            return []
        got = jparse(text) or {}
        got["_opened"] = list(opened or [])[:6]
        # A search that found nothing is an answer worth keeping; a search that crashed is not.
        cache_put(ck, got)
    out = []
    u = str(got.get("url") or "").strip()
    if u.startswith("http") and not SKIP_HOST.search(u):
        out.append((u, bool(got.get("is_official")), got.get("why")))
    return out


def watchlist_urls(w):
    """The URLs already on the record. A fallback for when the search comes back empty."""
    out = []
    for u in ([w.get("sota_url"), w.get("homepage_or_repo")] + list(w.get("sources") or [])):
        m = re.match(r'(https?://[^\s)]+)', str(u or "").strip())
        if not m:
            continue
        u = m.group(1).rstrip(".,)")
        if SKIP_HOST.search(u) or u in [x[0] for x in out]:
            continue
        out.append((u, None, "listed on the watchlist entry"))
    return out[:3]


PUBLISHER_P = """Who publishes the page at {url}, and is it the home of the benchmark "{bench}"?

Look the page up. I need to know whether this page belongs to the team that created the benchmark
"{bench}", or to somebody else -- for example the authors of one system that is evaluated ON that
benchmark, or a site that aggregates numbers across many benchmarks.

This matters because a results table looks the same either way. `github.com/MAGIC-AI4Med/DiagGym`
was taken for DDXPlus's official leaderboard; DiagGym is a different system, and DDXPlus is a
dataset from another group entirely.

Reply with JSON only:
{{"kind": "benchmark_home" | "other_method" | "aggregator" | "unclear",
  "who": "<who actually publishes this page>",
  "why": "<one sentence, citing what you found>"}}"""


def verify_publisher(bench, url):
    """Whose page is this, checked against the open web. Used for URLs that came off the watchlist
    rather than out of a search -- those never had their publisher established, and the table alone
    cannot establish it."""
    ck = _ck("boardpub", SEARCH_VERSION, bench, url)
    got = cache_get(ck)
    if got is None:
        try:
            from resolve_external import hosted_search
            text, _ = hosted_search(PUBLISHER_P.format(url=url, bench=bench), timeout=200)
        except Exception:
            return None
        got = jparse(text) or {}
        if got.get("kind"):
            cache_put(ck, got)
    return got or None


def judge_board(bench, url, board):
    """Is this parsed table a leaderboard at all, and whose? Cached on the content hash, so a
    board that changed is judged again and one that did not is not paid for twice."""
    cols = board.get("columns") or []
    sample = "\n".join(" | ".join(str(c)[:40] for c in r[:8]) for r in (board.get("rows") or [])[:6])
    ck = _ck("boardjudge", JUDGE_VERSION, bench, board.get("sha"), str(cols)[:200])
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(JUDGE_P.format(bench=bench, url=url,
                                            cols=str(cols)[:1200], rows=sample[:2500]))) or {}
        except Exception:
            return None
        if got.get("kind"):
            cache_put(ck, got)
    return got or None


# Column names that carry the thing, per board shape. Mechanical: no judgment, just naming.
NAME_COLS = ("model", "system", "method", "agent", "name", "team")
SCORE_COLS = ("success rate", "score", "test (%)", "dev (%)", "accuracy", "ex", "pass")


def pick(cols, wanted):
    low = [str(c).strip().lower() for c in cols]
    for w in wanted:
        for i, c in enumerate(low):
            if c == w:
                return i
    for w in wanted:
        for i, c in enumerate(low):
            if w in c:
                return i
    return None


def rows_from(board, name_col=None, score_col=None):
    """`name_col`/`score_col` come from the judge, which has seen the rows. The keyword lists
    below are the fallback for when it names a column that is not in the header."""
    cols = board.get("columns") or []
    low = [str(c).strip().lower() for c in cols]
    ni = low.index(str(name_col).strip().lower()) if str(name_col).strip().lower() in low else None
    si = low.index(str(score_col).strip().lower()) if str(score_col).strip().lower() in low else None
    if ni is None: ni = pick(cols, NAME_COLS)
    if si is None: si = pick(cols, SCORE_COLS)
    if ni is None or si is None:
        return [], (ni, si)
    # A board may report several scores per row (BIRD has Dev and Test). Keep every numeric column
    # under its own name rather than silently choosing one -- which column is "the" score is the
    # same decision the metric axis exists to make, and it is not made here.
    out = []
    for r in board["rows"]:
        if len(r) <= max(ni, si):
            continue
        # One cell, several lines: these boards put the institution under the system name.
        # Keep the first line -- it is the entry -- and file the rest as a field.
        cell = re.sub(r'[ \t]+', ' ', str(r[ni])).strip()
        parts = [p.strip() for p in cell.split("\n") if p.strip()]
        name = parts[0] if parts else ""
        if not name or name.lower() in ("model", "system", "name"):
            continue
        scores = {}
        for i, c in enumerate(cols):
            if i == ni or i >= len(r):
                continue
            v = str(r[i]).strip().rstrip("%")
            try:
                float(v)
            except ValueError:
                continue
            scores[str(c).strip() or f"col{i}"] = str(r[i]).strip()
        if not scores:
            continue
        extra = {str(c).strip(): re.sub(r'\s+', ' ', str(r[i])).strip()
                 for i, c in enumerate(cols) if i < len(r) and str(c).strip()
                 and str(c).strip() not in scores and i != ni and str(r[i]).strip()}
        if len(parts) > 1:
            extra.setdefault("name_cell_extra", " | ".join(parts[1:]))
        out.append({"system": name, "scores": scores,
                    "primary_score": str(r[si]).strip(),
                    "primary_column": str(cols[si]).strip(),
                    "fields": extra})
    return out, (ni, si)


def boards_for_record(f, d, apply=False, stamp=None, verbose=True):
    """Find, judge and store this record's official leaderboard(s). One record, callable.

    Order matters: this runs between extraction and linking. Linking writes onto rows that a later
    extraction rebuilds, so a board fetched after the rows were rebuilt is a board nothing points
    at, and a link written before them is a link the rebuild destroys.
    """
    stamp = stamp or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    w = WATCH.get(norm(re.split(r'[(（:]', d.get("benchmark", ""))[0]))
    if not w:
        return
    urls = find_board_url(d["benchmark"], w) or watchlist_urls(w)
    if not urls:
        return
    boards = []
    # A board that could not be fetched is not a board that does not exist, and without a record
    # of the failure both look like "no official leaderboard". The failure is kept with the URL and
    # the status, so a later run can retry the transient ones and stop retrying the dead.
    failed = []
    for u, searched_official, why in urls:
        try:
            got = extract(u)
        except Exception as e:
            code = getattr(e, "code", None) or getattr(getattr(e, "reason", None), "errno", None)
            failed.append({"url": u, "error": type(e).__name__, "status": code,
                           "detail": str(e)[:120], "at": stamp})
            verbose and print(f"  {d['benchmark'][:30]}: fetch failed {type(e).__name__}"
                              f"{' ' + str(code) if code else ''} {u[:60]}")
            continue
        for b in got:
            if not (b.get("rows") or []):
                continue
            j = judge_board(d["benchmark"], b["source"], b) or {}
            kind = j.get("kind")
            # A table that parsed is not thereby a leaderboard. This is the step that keeps a
            # dataset schema out of the record.
            if kind not in ("official", "third_party_aggregator"):
                verbose and print(f"  {d['benchmark'][:30]}: {b['route']} rejected -- "
                      f"{kind or 'unjudged'}: {str(j.get('why'))[:70]}")
                continue
            # A watchlist URL never had its publisher established -- the search channel does
            # that, and this one skipped it. Establish it before calling the page official.
            pub = None
            if searched_official is None:
                pub = verify_publisher(d["benchmark"], b["source"]) or {}
                if pub.get("kind") == "other_method":
                    verbose and print(f"  {d['benchmark'][:30]}: dropped -- page belongs to "
                          f"{str(pub.get('who'))[:40]}, not this benchmark")
                    continue
                if pub.get("kind") == "aggregator":
                    kind = "third_party_aggregator"
                elif pub.get("kind") != "benchmark_home":
                    kind = "publisher_unclear"
            rows, (ni, si) = rows_from(b, j.get("system_column"), j.get("primary_column"))
            if not rows:
                verbose and print(f"  {d['benchmark'][:30]}: judged {kind} but no usable rows "
                      f"(name col={ni}, score col={si})")
                continue
            boards.append({"source": "official_leaderboard", "url": b["source"],
                           "route": b["route"], "content_sha": b["sha"],
                           "retrieved_at": stamp, "columns": b["columns"],
                           "board_kind": kind, "board_kind_reason": j.get("why"),
                           "published_by": j.get("published_by"),
                           "publisher_checked": (pub or {}).get("kind"),
                           "publisher_is": (pub or {}).get("who"),
                           "judge_version": JUDGE_VERSION,
                           "found_by": "web_search" if searched_official is not None else "watchlist",
                           "search_said_official": searched_official,
                           "n_rows": len(rows), "entries": rows})
        if boards:
            break     # the searched URL answered; do not also scrape the fallbacks
    if not boards:
        # A run that now finds nothing must RETRACT what an earlier run stored, not leave it
        # standing: a board that the current judge rejects must not survive because the no-boards
        # path returned without writing.
        if apply and d.get("leaderboard_official"):
            stale = d.pop("leaderboard_official")
            d.setdefault("provenance", {})["board_retracted"] = {
                "judge_version": JUDGE_VERSION, "at": stamp,
                "urls": [b.get("url") for b in stale]}
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
            verbose and print(f"  {d['benchmark'][:30]}: RETRACTED {len(stale)} board(s) stored by an "
                  f"earlier judge")
        return
    if verbose:
        print(f"\n{d['benchmark'][:56]}")
    for b in (boards if verbose else []):
        top = sorted(b["entries"],
                     key=lambda e: -(float(re.sub(r'[^\d.]', '', e["primary_score"]) or 0)
                                     if re.search(r'\d', e["primary_score"]) else 0))[:4]
        print(f"  {b['url'][:66]}   [{b['board_kind']}]")
        print(f"     {b['n_rows']} entries, primary column '{top and top[0]['primary_column']}'")
        for e in top:
            print(f"       {e['primary_score']:>8}  {e['system'][:44]}")
    if apply:
        d["leaderboard_official"] = boards
        # A URL that fetched this time is dropped from the failure list; one that failed is recorded
        # with when and why. Without this the record would say "no official leaderboard" for a page
        # that was only rate-limited.
        ok = {b.get("url") for b in boards}
        d["board_fetch_failed"] = [x for x in failed if x["url"] not in ok] or None
        json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
    return boards


def main():
    apply = "--apply" in sys.argv
    # --current: only records built by the current extractor. The rest are stale and will be
    # re-extracted anyway; searching the web for their boards now pays for an answer that a later
    # re-extraction has no reason to keep.
    current = "--current" in sys.argv
    cur_ver = None
    if current:
        from _audit_t1_v3 import EXTRACT_VERSION as cur_ver                    # noqa: N806
    only = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    todo = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if only and only.lower() not in d.get("benchmark", "").lower():
            continue
        if d.get("out_of_scope") or not (d.get("leaderboard") or []):
            continue
        if current and (d.get("provenance") or {}).get("extract_version") != cur_ver:
            continue
        todo.append((f, d))
    print(f"{len(todo)} records to search")

    def one(fd):
        return boards_for_record(fd[0], fd[1], apply, stamp)

    config.require_endpoint()
    config.api_key()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fu in as_completed([ex.submit(one, fd) for fd in todo]):
            try:
                fu.result()
            except Exception as e:
                print(f"  worker failed: {type(e).__name__} {str(e)[:70]}")
    print(f"\ntokens in/out {usage[0]}/{usage[1]}")
    print(f"{'written' if apply else 'dry run; pass --apply to write'}")


if __name__ == "__main__":
    main()
