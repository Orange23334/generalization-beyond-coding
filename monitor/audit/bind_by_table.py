#!/usr/bin/env python3
"""Bind a score to its benchmark by where it sits in the table, not only by a nearby sentence.

`binding_colocated` requires the sentence that names the benchmark to sit beside the number. Many
rows fail on that alone -- the quote is real, it is in the paper, it names the benchmark, and the
number is somewhere else. That is not a defect in those papers. It is how papers are written: which
benchmarks were evaluated goes in the prose, the numbers go in a table.

That check demands the WEAKEST form of the evidence and ignores the strongest form already in the
record. A number sitting under a column headed `Bamboogle`, or in a table captioned "Results on
Bamboogle", is bound to Bamboogle more directly than any sentence can manage.

Precedence matters and runs one way: the COLUMN decides. A multi-benchmark table is captioned for
all of them and gives each a column, so a caption that names this benchmark while the column names
a different one means the number belongs to the other benchmark -- the caption must not be allowed
to override that. Row group next, caption last.

    python bind_by_table.py            # dry run: counts what would change
    python bind_by_table.py --apply
"""
import os, re, sys, json, glob, collections
import config

D = config.D
VERSION = "bt1"


def K(s):
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def names_of(d):
    out = []
    for x in [d.get("benchmark")] + (d.get("aliases") or []):
        k = K(x)
        if len(k) >= 4:
            out.append(k)
        # The bare name in front of a parenthetical: "CRAG (Comprehensive RAG Benchmark)".
        head = K(str(x or "").split("(")[0].split(":")[0])
        if len(head) >= 4:
            out.append(head)
    return list(dict.fromkeys(out))


def hits(val, keys):
    v = K(val)
    return bool(v) and any(k in v or v in k for k in keys)


def main():
    apply = "--apply" in sys.argv
    stat = collections.Counter()
    files, moved = {}, []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        keys = names_of(d)
        if not keys: continue
        touched = False
        for r in d.get("leaderboard") or []:
            if r.get("benchmark_binding_verified") is not False: continue
            if r.get("from_defining_paper"): continue
            # The quote must still name the benchmark. This relaxes WHERE the evidence may sit,
            # never whether there is any.
            if not r.get("binding_quote_names_benchmark"): continue

            cell = r.get("score_cell") or {}
            col, grp, cap = r.get("score_column"), r.get("row_group"), cell.get("caption")

            # A column naming a DIFFERENT benchmark is disqualifying, and it outranks the caption.
            other_cols = [c.get("header") for c in (cell.get("columns") or [])]
            if col and not hits(col, keys) and any(hits(c, keys) for c in other_cols if c):
                stat["column names another benchmark -- left alone"] += 1
                continue

            where = ("column" if hits(col, keys) else
                     "row group" if hits(grp, keys) else
                     "caption" if hits(cap, keys) else None)
            if not where:
                stat["no table evidence either"] += 1
                continue

            r["benchmark_binding_verified"] = True
            r["binding_established_by"] = f"table_{where.replace(' ', '_')}"
            r["binding_table_evidence"] = str(
                {"column": col, "row group": grp, "caption": cap}[where])[:200]
            stat[f"bound by {where}"] += 1
            touched = True
            if len(moved) < 8:
                moved.append((d["benchmark"][:24], str(r.get("method"))[:20], where,
                              str({"column": col, "row group": grp, "caption": cap}[where])[:44]))
        if touched:
            files[f] = d

    for k, v in stat.most_common():
        print(f"   {v:5}  {k}")
    print(f"\n{sum(v for k, v in stat.items() if k.startswith('bound'))} rows gain a binding, "
          f"across {len(files)} records")
    for b, m, w, e in moved:
        print(f"   {b:26}{m:22}by {w:10}\u300e{e}\u300f")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["table_binding_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"written to {len(files)} records")
    else:
        print("dry run; pass --apply to write")


if __name__ == "__main__":
    main()
