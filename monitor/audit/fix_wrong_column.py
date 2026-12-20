#!/usr/bin/env python3
"""Correct the scores that were read from the wrong column of the right table.

A row can take its number from a column other than the one named after the benchmark, in a table
that has such a column. The failure is invisible to every other gate: the number is real, the
quote is real, the paper really does evaluate on this benchmark, and the attribution check confirms
the number belongs to the method -- it just belongs to it on a different dataset, or it is the
mean over several datasets.

Nothing here is a judgment. `score_cell` records every cell of the row with its column header, and
the benchmark's own aliases are already in the record; when exactly one column is named after this
benchmark, the value in that column is this benchmark's score, and the value that was stored is
some other dataset's. The correction is a lookup in evidence that has already been collected.

What must NOT survive the correction is anything derived from the old number. The attribution
verdict was computed against it and is not evidence about the new one, so it is dropped rather
than carried.

    python fix_wrong_column.py            # show
    python fix_wrong_column.py --apply
"""
import os, re, sys, json, glob
from collections import Counter
import config

D = config.D
FIX_VERSION = "col1"


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


CLEAN_NUM = re.compile(r'[-+]?\d+(?:\.\d+)?\s*%?(?:\s*[\u00b1]\s*\d+(?:\.\d+)?)?')


def lead(s):
    m = re.search(r'-?\d+(?:\.\d+)?', str(s or ""))
    return m.group() if m else None


def named_columns(cell, aliases):
    out = []
    for x in cell.get("columns") or []:
        h, g = norm(x.get("header")), norm(x.get("group"))
        if any(a and (a in h or a in g) for a in aliases):
            out.append(x)
    return out


def main():
    apply = "--apply" in sys.argv
    fixed, skipped = [], Counter()
    files = {}
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        aliases = [norm(a) for a in [d.get("benchmark", "")] + list(d.get("aliases") or [])
                   if a and len(norm(a)) >= 4]
        touched = False
        for r in (d.get("leaderboard") or []):
            cell, sc = r.get("score_cell"), r.get("score")
            if not cell or not sc:
                continue
            n = lead(sc)
            if not n:
                continue
            here = [x for x in cell["columns"] if n in str(x.get("value"))]
            if not here:
                continue
            if r.get("score_reviewed"):
                # A reviewed score was read from the paper's own table and confirmed by a second
                # reader, with the source line recorded. A pattern that disagrees with it must not
                # overwrite it.
                skipped["read off the paper by hand; not overwritten"] += 1
                continue
            named = named_columns(cell, aliases)
            if not named:
                continue
            if here[0]["index"] in [x["index"] for x in named]:
                continue
            # The row took a different column. Correct it only when the benchmark's own column is
            # unambiguous and holds a number -- two candidate columns is a question, not a lookup.
            # A replacement must parse as a number and nothing else. `\colorbox{lightgreen}{52}`
            # cleaned to `lightgreen52`, which has a leading number by any lenient test and is not
            # a score. A value this step cannot read cleanly is flagged, never written.
            cand = [x for x in named if CLEAN_NUM.fullmatch(str(x.get("value") or "").strip())]
            if len(cand) != 1:
                skipped[f"{len(cand)} named columns with a number"] += 1
                r["wrong_column_suspected"] = True
                r["wrong_column_note"] = (f"score came from '{here[0].get('header')}'; "
                                          f"{len(cand)} columns are named after this benchmark")
                touched = True
                continue
            good = cand[0]
            fixed.append((d["benchmark"][:26], str(r.get("method"))[:20], str(sc)[:12],
                          str(here[0].get("header"))[:16], str(good.get("value"))[:12],
                          str(good.get("header"))[:16]))
            r["score_before_column_fix"] = sc
            r["score_from_column"] = here[0].get("header")
            r["score"] = good.get("value")
            r["score_column"] = good.get("header")
            r["score_column_direction"] = good.get("direction")
            r["score_column_corrected"] = True
            # Everything derived from the old number is about the old number.
            for k in ("attribution_verdict", "attribution_ok", "attribution_note",
                      "attribution_corrected_score", "on_official_board"):
                r.pop(k, None)
            touched = True
        if touched:
            d.setdefault("provenance", {})["column_fix_version"] = FIX_VERSION
            files[f] = d

    print(f"corrected {len(fixed)} rows in {len(files)} records")
    for x in fixed[:20]:
        print(f"   {x[0]:28}{x[1]:22}{x[2]:>12} [{x[3]}]  ->  {x[4]:>10} [{x[5]}]")
    if skipped:
        print("\nleft alone, flagged for judgment:")
        for k, v in skipped.most_common():
            print(f"   {v:4}  {k}")
    if apply:
        for f, d in files.items():
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten. Corrected rows lost their attribution verdict: it was computed against "
              f"the\nnumber that has just been replaced, and re-deriving it is the attribution "
              f"stage's job.")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
