#!/usr/bin/env python3
"""Recover each table-sourced score's coordinates from the evidence already stored. No new calls.

Most scores come from tables and are stored as a bare row: `& Ours & 3.76 & 3.09 & 261 & ...`.
That row cannot say which column its number is in, which direction the column is scored, or which
group of the table it belongs to -- and all three decide whether the number means anything.

None of it needs re-extraction. The quote is in the record, the paper is in the full-text cache,
and `table_context` derives the rest by position. What this adds per row:

    score_cell.caption        what the table is of
    score_cell.row_group      the `\\multirow` / `\\multicolumn` label above the row
    score_cell.columns[]      every cell, with its column group, name and direction

and one mechanical verdict:

    row_group_mismatch        the row's group is an AGGREGATE -- Overall, Average, Total -- so the
                              number is pooled across several sources and belongs to none of them
                              (for example a row under `\\multirow{5}{*}{Overall}` that pools
                              three benchmarks).

A group that is neither an aggregate nor obviously this benchmark is left for judgment rather than
guessed at: whether a dataset name in a row group is THIS benchmark is not something a string test
can answer.

    python backfill_table_cells.py            # show
    python backfill_table_cells.py --apply
"""
import os, re, sys, json, glob
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fulltext_lib import fulltext                                       # noqa: E402
from table_context import cell_context                                  # noqa: E402
import config                                                           # noqa: E402

D = config.D
CELL_VERSION = "tc1"

# A row under one of these is a pooled figure, not a result on any single source. Mechanical: these
# are not benchmark names in any corpus, they are the words tables use for a total.
AGGREGATE = re.compile(r'^\s*(overall|average|avg\.?|mean|total|all|sum|macro|micro)\b', re.I)


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


def main():
    apply = "--apply" in sys.argv
    only = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    files = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        if only and only.lower() not in d.get("benchmark", "").lower():
            continue
        files.append((f, d))

    # One full text per paper, not per row.
    by_ax = defaultdict(list)
    for f, d in files:
        for i, r in enumerate(d.get("leaderboard") or []):
            if r.get("score") and r.get("arxiv") and r.get("score_evidence_quote"):
                by_ax[r["arxiv"]].append((f, d, i, r))
    print(f"{len(files)} records | {sum(len(v) for v in by_ax.values())} rows over "
          f"{len(by_ax)} papers")

    stat = Counter()
    mismatches, unknown_groups = [], Counter()
    for n, (ax, rows) in enumerate(by_ax.items(), 1):
        body = fulltext(ax) or ""
        if not body:
            stat["no_fulltext"] += len(rows); continue
        for f, d, i, r in rows:
            c = cell_context(body, r["score_evidence_quote"])
            if not c:
                stat["not_a_table_row"] += 1
                continue
            stat["located"] += 1
            aliases = [d.get("benchmark", "")] + list(d.get("aliases") or [])
            g = c.get("row_group")
            if g:
                stat["has_group"] += 1
                if AGGREGATE.match(g):
                    stat["group_is_aggregate"] += 1
                    r["row_group_mismatch"] = True
                    r["row_group"] = g
                    mismatches.append((d["benchmark"][:30], str(r.get("method"))[:24],
                                       str(r.get("score"))[:12], g))
                elif any(norm(g) and norm(g) in norm(a) or norm(a) in norm(g)
                         for a in aliases if a):
                    stat["group_is_this_benchmark"] += 1
                    r["row_group"] = g
                else:
                    stat["group_needs_judgment"] += 1
                    r["row_group"] = g
                    r["row_group_unresolved"] = True
                    unknown_groups[g[:34]] += 1
            r["score_cell"] = c
        if n % 200 == 0:
            print(f"  {n}/{len(by_ax)} papers", flush=True)

    print("\n" + "=" * 70)
    for k, v in stat.most_common():
        print(f"  {k:26} {v}")
    print(f"\nrows whose table group is an AGGREGATE (pooled, belongs to no single source): "
          f"{stat['group_is_aggregate']}")
    for x in mismatches[:14]:
        print(f"   {x[0]:32}{x[1]:26}{x[2]:>12}   group={x[3][:24]}")
    print(f"\ngroups needing a judgment ({sum(unknown_groups.values())} rows, "
          f"{len(unknown_groups)} distinct):")
    for g, c in unknown_groups.most_common(12):
        print(f"   {c:4}  {g}")

    if apply:
        for f, d in files:
            d.setdefault("provenance", {})["table_cell_version"] = CELL_VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
