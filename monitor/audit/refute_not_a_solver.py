#!/usr/bin/env python3
r"""Rows whose own type judgment says they are not a system that solves anything.

A comparison table can be read sideways: the row is the *evaluated target* -- another benchmark, a
dataset, a harness -- and not the thing being ranked, yet its name lands in the method column with
a number beside it. The type judge sees that and writes it down in `method_type_reason`:

    "This is a benchmark/harness, not a solver: the excerpts describe constructing <the benchmark>
     and evaluating..."

but `method_type` still has to be one of model / single_agent / multi_agent, so the sentence goes
in the reason field and the row gets a type anyway. Without a gate that reads the reason, the row
passes every check and is shown as a verified result.

Same shape as `refute_unnameable_rows.py` (a row that names nothing) and `refute_relative_scores.py`
(a number that is not a score): the finding already exists in the record and needs a gate that acts
on it. Nothing is deleted -- the row keeps its number and its paper, and stops claiming to be a
system's result.

    python refute_not_a_solver.py            # dry run
    python refute_not_a_solver.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSION = "notsolver1"

# The judge's own words. Anchored to statements ABOUT WHAT THE ROW IS -- `not a solver`,
# `is a benchmark` -- and deliberately not to `evaluates`, `used to test` or `benchmark for`, which
# appear in perfectly good descriptions of systems that were evaluated ON something.
NOT_A_SOLVER = re.compile(
    r'\b(?:'
    r'(?:is|it\'s|this is)\s+(?:a|an|the)\s+(?:benchmark|dataset|harness|evaluation\s+suite|'
    r'test\s+suite|corpus|leaderboard)\b'
    r'|benchmark\s*/\s*harness,\s*not\s+a\s+(?:solver|system|method|model)'
    r'|not\s+a\s+(?:solver|solving\s+system|method)\s*(?:[.,;]|$)'
    r'|(?:is|names)\s+the\s+(?:benchmark|dataset)\s+itself'
    r')', re.I)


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
            why = str(r.get("method_type_reason") or "")
            m = NOT_A_SOLVER.search(why)
            if not m:
                continue
            stat["the type judge said this row is not a solver"] += 1
            if r.get("method_name_is_real_system") is False:
                stat["  already refused for another reason"] += 1
                continue
            r["method_name_was"] = r.get("method")
            r["method_name_is_real_system"] = False
            r["method_name_note"] = (
                f"the method-type judgment says this row is not a system that solves the "
                f"benchmark: “{why[:150]}”. A benchmark, dataset or harness in a method column is "
                f"the thing being evaluated, not a result to rank")
            r["not_a_solver_version"] = VERSION
            stat["  refused"] += 1
            touched = True
            if len(shown) < 14:
                shown.append((d.get("benchmark", "")[:22], str(r.get("method"))[:22],
                              str(r.get("score"))[:11], m.group(0)[:34]))
        if touched:
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:52}{v}")
    print("\n  refused — a benchmark, dataset or harness in a method column:")
    for b, mm, s, w in shown:
        print(f"    {b:24}{mm:24}{s:>12}   “{w}”")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["not_a_solver_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\n  written to {len(files)} records")
    else:
        print("\n  dry run; pass --apply to write")


if __name__ == "__main__":
    main()
