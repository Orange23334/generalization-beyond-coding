#!/usr/bin/env python3
"""Put the official board and the paper rows side by side, and say where they disagree.

A record holds two kinds of evidence about the same benchmark. `leaderboard` rows come from
papers: each has a quote, a citation anchor, an attribution verdict, and -- when it was checked --
a repository. `leaderboard_official` entries come from the benchmark's own board: no full text, so
no quote to verify, but the benchmark's team standing behind the number.

They overlap. The same system is often on both, and rendering both shows one system twice, with
two scores and no indication that they are the same entry.

The obvious fix -- drop the duplicate -- is the wrong one. When the two numbers AGREE, the paper
row is corroborated by the benchmark's own host, which is a stronger claim than either source makes
alone. When they DISAGREE, that is the most informative thing in the record: a published number
that the benchmark's own board does not reproduce. Delete either side and the finding is gone,
silently, with the record still looking complete.

So nothing is deleted. The two sides are LINKED, in both directions:

    board entry  ->  matched_paper_row, paper_score, agrees
    paper row    ->  on_official_board {url, rank, board_score, agrees}

and the renderer shows each system once, on the paper row, carrying its board rank. A system on the
board and in no paper keeps its own line -- those are exactly the entries the citation sweep cannot
see, and they are usually at the top.

Duplicate BOARDS -- one board reached through two URLs -- are a different thing and are mechanical:
same `content_sha`, same board.

Name matching is not mechanical. `Pointer Agent w/ Opus 4.7` and `Pointer` are the same system;
`GPT-4` and `GPT-4o` are not, and neither are `AgentS2` and `AgentS3`. Exact match after
normalisation is taken as given; everything else is put to a model with both names and the context
that a version or backbone suffix distinguishes systems rather than decorating one.

    python link_official_boards.py OSWorld
    python link_official_boards.py --all --apply
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True

D = config.D
# Three judgments, three stamps. They change independently; with one stamp for all of them, a
# change to the comparison logic would re-run every name match although its prompt had not
# changed.
MATCH_VERSION = "m1"   # name -> is this the same system
COLUMN_VERSION = "c1"  # metric -> which board column reports it
LINK_VERSION = "l3"    # how the two sides are compared once matched (no cache of its own)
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


def llm(prompt, maxtok=700):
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


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


def num(s):
    m = re.search(r'-?\d+(?:\.\d+)?', str(s or ""))
    return float(m.group()) if m else None


def toks(s):
    return {t for t in re.split(r'[^a-z0-9]+', str(s or "").lower()) if len(t) > 2}


MATCH_P = """Are these two names the same system evaluated on the benchmark "{bench}"?

  A (from the benchmark's official leaderboard): "{a}"
  B (from a paper's results table):              "{b}"

The board often appends the backbone or the run configuration to a system's name -- "Pointer Agent
w/ Opus 4.7" and "Pointer Agent" are the same system. But a version number or a different backbone
can be what DISTINGUISHES two systems: "GPT-4" and "GPT-4o" are different models, "AgentS2" and
"AgentS3" are different systems, and "GPT-4 + DIN-SQL" is DIN-SQL, not plain GPT-4.

Answer "same" only if a reader of this benchmark's literature would take them to be the same
system. If the difference is a version, a backbone swap, or an added method, answer "different".

Reply with JSON only:
{{"same": true|false, "why": "<one short sentence>"}}"""


def same_system(bench, a, b):
    ck = _ck("boardmatch", MATCH_VERSION, bench, norm(a), norm(b))
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(MATCH_P.format(bench=bench, a=a, b=b))) or {}
        except Exception:
            return None
        if "same" in got:
            cache_put(ck, got)
    return got


COLUMN_P = """A paper reports a score on the benchmark "{bench}" under the metric:

    {metric}

The benchmark's official leaderboard has these numeric columns for the same system:

    {cols}

Which column, if any, reports the SAME measure as the paper's metric? Two names may differ and
still be the same measure ("EX" and "Execution Accuracy"; "SR" and "Success rate"). Two names may
look similar and be different measures ("Dev" and "Test" are different splits; "node F1" and
"edge F1" are different quantities; a COMET score is not an accuracy).

Comparing a paper's number against the wrong column manufactures disagreements: `gpt-4` was read
as 60.84 on the board against 97.23 in the paper, which is two different quantities, not a
contradiction.

Reply with JSON only:
{{"column": "<exact column name>" or null, "why": "<one short sentence>"}}
Answer null if no column reports the paper's metric, or if you cannot tell."""


def board_column_for(bench, metric, cols):
    """Which board column is this paper row's metric? None means: not comparable, do not compare."""
    if not metric or not cols:
        return None
    ck = _ck("boardcol", COLUMN_VERSION, bench, str(metric)[:80], "|".join(sorted(cols)))
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(COLUMN_P.format(bench=bench, metric=str(metric)[:200],
                                             cols="\n    ".join(cols)))) or {}
        except Exception:
            return None
        if "column" in got:
            cache_put(ck, got)
    c = got.get("column")
    return c if c in cols else None


def agree(x, y):
    """Do two reported numbers agree? Both are rounded published figures, and the boards report
    percentages either as 57.0 or as 0.570, so a scale factor of 100 is a formatting difference and
    not a disagreement."""
    a, b = num(x), num(y)
    if a is None or b is None:
        return None
    for f in (1.0, 100.0, 0.01):
        if abs(a - b * f) <= 0.051 * max(1.0, abs(a)) / 10 + 0.05:
            return True
    return False


def link_record(d, apply=False):
    bench = d["benchmark"]
    boards = d.get("leaderboard_official") or []
    rows = [r for r in (d.get("leaderboard") or []) if r.get("score")]
    if not boards or not rows:
        return None

    # Same board reached twice through different URLs. Mechanical: the bytes are identical.
    seen_sha, kept = set(), []
    for b in boards:
        if b.get("content_sha") in seen_sha:
            continue
        seen_sha.add(b.get("content_sha")); kept.append(b)
    dropped_boards = len(boards) - len(kept)

    by_norm = {}
    for r in rows:
        by_norm.setdefault(norm(r.get("method")), r)

    n_exact = n_judged = n_agree = n_disagree = n_nocmp = n_ambig = 0
    report = []
    for b in kept:
        ranked = sorted(b.get("entries") or [], key=lambda e: -(num(e.get("primary_score")) or -1e9))
        # PASS 1 -- match names only. Deciding agreement inside this loop would turn one system
        # into several conflicts: a board can list several configurations of one system, and each
        # would be compared against the single paper row as though the paper had contradicted the
        # board every time.
        hits = {}
        for rank, e in enumerate(ranked, 1):
            e["rank"] = rank
            sysname = e.get("system") or ""
            hit = by_norm.get(norm(sysname))
            how = "exact"
            if hit is None:
                st = toks(sysname)
                cands = [r for r in rows if len(st & toks(r.get("method"))) >= 1][:4]
                for c in cands:
                    v = same_system(bench, sysname, c.get("method"))
                    n_judged += 1
                    if v and v.get("same"):
                        hit, how = c, "judged"
                        break
            else:
                n_exact += 1
            if hit is None:
                continue
            e["matched_paper_row"] = hit.get("method")
            e["matched_by"] = how
            hits.setdefault(id(hit), (hit, []))[1].append(e)

        # PASS 2 -- compare, but only where there is one thing to compare against.
        for hit, es in hits.values():
            col = board_column_for(bench, hit.get("metric"),
                                  list((es[0].get("scores") or {}).keys()))
            if len(es) > 1:
                # Several board configurations of one system. Which of them this paper row reports
                # is not determined by anything in either source, so it is not asserted.
                n_ambig += 1
                for e in es:
                    e["matched_paper_score"] = hit.get("score")
                    e["agrees_with_paper"] = None
                    e["not_compared_reason"] = (f"the board lists {len(es)} configurations of this "
                                                f"system; which one this paper row reports is not "
                                                f"determined")
                hit["on_official_board"] = {
                    "url": b.get("url"), "board_kind": b.get("board_kind"),
                    "comparable": False,
                    "not_comparable_reason": (f"{len(es)} board entries are this system under "
                                              f"different configurations"),
                    "board_column": col,
                    "configurations": [{"rank": e.get("rank"), "system": e.get("system"),
                                        "score": (e.get("scores") or {}).get(col)
                                                 or e.get("primary_score")} for e in es]}
                continue
            e = es[0]
            bscore = (e.get("scores") or {}).get(col) if col else None
            if bscore is None and not hit.get("metric"):
                col, bscore = e.get("primary_column"), e.get("primary_score")
            ok = agree(hit.get("score"), bscore) if bscore is not None else None
            n_agree += bool(ok); n_disagree += (ok is False); n_nocmp += (ok is None)
            e["matched_paper_score"] = hit.get("score")
            e["matched_paper_metric"] = hit.get("metric")
            e["compared_column"] = col
            e["compared_board_score"] = bscore
            e["agrees_with_paper"] = ok
            if ok is None:
                e["not_compared_reason"] = ("the paper's metric is not a column on this board"
                                            if hit.get("metric") else "the paper row has no metric")
            hit["on_official_board"] = {"url": b.get("url"), "rank": e.get("rank"),
                                        "board_score": bscore if bscore is not None else e.get("primary_score"),
                                        "board_column": col or e.get("primary_column"),
                                        "board_primary_score": e.get("primary_score"),
                                        "comparable": ok is not None,
                                        "board_kind": b.get("board_kind"),
                                        "board_system": e.get("system"),
                                        "matched_by": e.get("matched_by"), "agrees": ok}
            if ok is False:
                report.append((e.get("system"), bscore, hit.get("method"), hit.get("score"), col))

    unmatched = sum(1 for b in kept for e in (b.get("entries") or [])
                    if not e.get("matched_paper_row"))
    d["leaderboard_official"] = kept
    d.setdefault("provenance", {}).update({"board_link_version": LINK_VERSION,
                                          "board_match_version": MATCH_VERSION,
                                          "board_column_version": COLUMN_VERSION})
    return {"bench": bench, "boards": len(kept), "dup_boards": dropped_boards,
            "exact": n_exact, "judged_calls": n_judged, "agree": n_agree,
            "disagree": n_disagree, "not_comparable": n_nocmp, "ambiguous": n_ambig,
            "board_only": unmatched, "conflicts": report}


def main():
    apply = "--apply" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    files = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not (d.get("leaderboard_official") or []):
            continue
        if "--all" in sys.argv or (args and any(a.lower() in d["benchmark"].lower() for a in args)):
            files.append((f, d))
    if not files:
        print("usage: link_official_boards.py <benchmark substring> | --all  [--apply]")
        return

    tot = {"agree": 0, "disagree": 0, "not_comparable": 0, "ambiguous": 0,
           "board_only": 0, "exact": 0, "dup_boards": 0}

    def one(fd):
        f, d = fd
        s = link_record(d, apply)
        if not s:
            return None
        if apply:
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        return s

    outs = []
    config.require_endpoint()
    config.api_key()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for fu in as_completed([ex.submit(one, fd) for fd in files]):
            try:
                s = fu.result()
            except Exception as e:
                print(f"  failed: {type(e).__name__} {str(e)[:70]}"); continue
            if s:
                outs.append(s)
                for k in tot:
                    tot[k] += s[k]

    for s in sorted(outs, key=lambda x: -x["disagree"]):
        print(f"\n{s['bench'][:60]}")
        print(f"  {s['boards']} board(s){' (+%d duplicate dropped)' % s['dup_boards'] if s['dup_boards'] else ''}"
              f" | matched {s['exact']} exact + judged | agree {s['agree']} | "
              f"disagree {s['disagree']} | not comparable {s['not_comparable']} | "
              f"several configs {s['ambiguous']} | board-only {s['board_only']}")
        for sysn, bs, meth, ps, col in s["conflicts"][:6]:
            print(f"     CONFLICT  board {str(bs):>8} {sysn[:26]:28} vs paper {str(ps):>9} "
                  f"{str(meth)[:24]:26} [{str(col)[:18]}]")

    print(f"\n{'-'*70}")
    print(f"{len(outs)} records | agree {tot['agree']} | disagree {tot['disagree']} | "
          f"not comparable {tot['not_comparable']} | several configs {tot['ambiguous']} | "
          f"board-only {tot['board_only']} | "
          f"duplicate boards dropped {tot['dup_boards']}")
    print(f"tokens in/out {usage[0]}/{usage[1]}")
    print("board-only entries are systems with no paper -- they are why the boards were fetched.")
    print(f"{'written' if apply else 'dry run; pass --apply to write'}")


if __name__ == "__main__":
    main()
