#!/usr/bin/env python3
r"""Rows that do not say whose result they are.

A row with no method name can still carry a verified score and sit at the top of its metric
column, with a `paper` field that is about something else entirely. A reader then sees a benchmark
apparently solved by a system nobody can identify.

Two shapes, one defect: the row names nothing a reader can look up.

  NO NAME        a score the audit would certify for a method it cannot name.
  "Ours"         rows labelled `Ours` / `ours` / `OURS` / `Our method` / `(Ours)`. Inside its own
                 paper that is unambiguous; on a page collecting eleven papers' results on one
                 benchmark, `Ours` appears eleven times meaning eleven different systems.

This is the same rule already applied to `\ours` macros by `resolve_method_macros.py` and enforced
by `render_leaderboard.status()`: a name that cannot be looked up cannot carry a verified score.
A nameless row is strictly worse than a macro — the macro at least says which one failed.

Nothing is deleted. The row keeps its number and its paper; it stops claiming to be a result.

    python refute_unnameable_rows.py            # dry run
    python refute_unnameable_rows.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
VERSION = "unnamed1"

# `Ours`, `ours`, `OURS`, `Our method`, `(Ours)`, `Ours (7B)`, `Proposed`, `This work`.
# Deliberately anchored: `OurAgent-7B` and `RoleRAG (ours)` name a system and are left alone --
# only a row whose WHOLE name is the self-reference is refused.
OURS = re.compile(r'^[\s\W]*(?:ours?|our\s+(?:method|model|system|approach|agent|framework|pipeline)|'
                  r'(?:the\s+)?proposed(?:\s+(?:method|model|system|approach))?|this\s+work|'
                  r'ours?\s*\([^)]*\))[\s\W]*$', re.I)


def main():
    apply = "--apply" in sys.argv
    stat, files, shown = collections.Counter(), {}, []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        touched = False
        for r in d.get("leaderboard") or []:
            m = str(r.get("method") or "").strip()
            paper = str(r.get("paper") or "").strip()
            if not m:
                kind, why = "no name at all", (
                    "this row carries no method name, so there is nothing to look up, attribute or "
                    "compare" + (f". It was extracted from “{paper[:90]}”" if paper else ""))
            elif OURS.match(m):
                kind, why = "named only 'Ours'", (
                    f"the table cell says {m!r} and nothing else. Inside its own paper that is "
                    f"unambiguous; here, beside other papers' rows on the same benchmark, it names "
                    f"no system" + (f". The paper is “{paper[:90]}”" if paper else ""))
            else:
                continue
            stat[kind] += 1
            if r.get("method_name_is_real_system") is False:
                stat["  already refused"] += 1
                continue
            r["method_name_was"] = m or None
            r["method_name_is_real_system"] = False
            r["method_name_note"] = why
            r["unnameable_version"] = VERSION
            stat[f"  {kind} -> refused"] += 1
            if len(shown) < 12:
                shown.append((d.get("benchmark", "")[:26], m or "(empty)",
                              str(r.get("score"))[:10], paper[:34]))
            touched = True
        if touched:
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:44} {v}")
    print()
    for b, m, s, p in shown:
        print(f"   {b:28}{m:16}{s:>10}   {p}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["unnameable_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
