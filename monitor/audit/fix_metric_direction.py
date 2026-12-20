#!/usr/bin/env python3
r"""Rows whose own metric says "lower is better" while their metric GROUP says the opposite.

A metric string can carry its own direction, for example

    SelfReflect score ↓

The arrow is the paper's, and it means a high value is a BAD result. But `metric_defs` clusters
metric names into groups (`SelfReflect score` with `F-score`, `overall score`, ... under one key
`score`) and marks the whole group `hib: true`. Read by the group alone, the worst row sorts to the
top wherever direction is consulted -- the table's sort, the saturation test, and the scaffold gain.

The group is not wrong to exist; it is wrong to be the only authority. A metric group is a
clustering of names, and clustering `F-score` with `SelfReflect score ↓` loses exactly the fact the
arrow was carrying. So direction becomes a per-ROW fact: what the row's own metric string states,
falling back to the group when it states nothing.

    python fix_metric_direction.py            # dry run
    python fix_metric_direction.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
VERSION = "dir1"

# Stated in the metric string itself. The arrows are what papers actually print in table headers.
LOWER = re.compile(r'[↓⬇]|\blower\s+is\s+better\b|\bthe\s+lower\s+the\s+better\b|\(\s*[↓⬇]\s*\)', re.I)
HIGHER = re.compile(r'[↑⬆]|\bhigher\s+is\s+better\b|\bthe\s+higher\s+the\s+better\b', re.I)

# Measures that are errors, costs or distances -- lower is better by what they are, not by an
# arrow. Kept separate from the arrow rule because this one is an inference and the arrow is not.
# ATTACK SUCCESS RATE IS DELIBERATELY ABSENT: it is the one measure here whose direction depends on
# what the benchmark is FOR. On a defence benchmark a lower ASR is better; on a jailbreak benchmark
# the attack's success IS the result and higher is better. An arrow printed by the paper settles
# it; the name never does.
BY_NATURE = re.compile(r'\b(?:error|loss|rmse|mae|mse|mape|perplexity|ppl|latency|cost|regret|'
                       r'violation|hallucination|toxicity|leakage|'
                       r'distance|gap|overhead|turns|steps|tokens|time|seconds)\b', re.I)


def stated_direction(metric_text):
    """True / False / None -- what the row's own metric string says, and nothing more."""
    m = str(metric_text or "")
    if LOWER.search(m):
        return False
    if HIGHER.search(m):
        return True
    return None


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
            met = r.get("metric")
            if not met:
                continue
            stated = stated_direction(met)
            if stated is None:
                # An inference, recorded as one: the field says where it came from, so a reader
                # can tell a printed arrow from our reading of the metric's name.
                if BY_NATURE.search(str(met)) and not LOWER.search(str(met)):
                    r["metric_hib"] = False
                    r["metric_hib_source"] = (
                        f"inferred from the measure's name — {met!r} names an error, a cost or a "
                        f"distance, and those are read the other way")
                    stat["direction inferred from the name of the measure"] += 1
                    touched = True
                continue
            r["metric_hib"] = stated
            r["metric_hib_source"] = f"stated in the row's own metric string: {str(met)[:70]!r}"
            stat[f"direction STATED in the metric string: {'higher' if stated else 'lower'} is better"] += 1
            touched = True
            if stated is False and len(shown) < 14:
                shown.append((d.get("benchmark", "")[:26], str(r.get("method"))[:20],
                              str(r.get("score"))[:12], str(met)[:26]))
        if touched:
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:62} {v}")
    print("\n  rows that say LOWER is better (their score was being read upside down):")
    for b, m, s, met in shown:
        print(f"    {b:28}{m:22}{s:>13}   {met}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["metric_direction_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
