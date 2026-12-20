#!/usr/bin/env python3
"""Is anything in the corpus a result of code that no longer exists? Answer with numbers, not memory.

A judgment made by code that has since changed can be reused as if it were still current: a
`--force` that re-reads the cache; enrichment destroyed by a re-extraction; a cached failure that
makes every retry a no-op; `maxtok` outside the cache key, so that raising it serves the truncated
answers back; a broken run's negative judgments carried forward into the next version.

This asks the question directly, across every axis on which a stored answer can be stale:

  1. stage versions   -- which extractor / rule version produced each record, against current
  2. carry-forward    -- prior-version judgments reused, and from which versions
  3. enrichment gaps  -- records whose rows were rebuilt after a stage last ran on them
  4. cached faults    -- `_error` objects sitting in the LLM cache, which are never retried
  5. rule versions    -- verdicts in the repo file stamped with an older rule

Nothing here changes anything. It prints what would have to be re-run, so that the decision is
made on the numbers.

    python check_staleness.py
"""
import os, sys, json, glob
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config                                                          # noqa: E402
D = config.D


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    from _audit_t1_v3 import EXTRACT_VERSION, PRIOR_EXTRACT_VERSIONS
    try:
        from verify_repro_by_repo import REPRO_VERSION
    except Exception:
        REPRO_VERSION = "?"

    recs = [(f, d) for f in sorted(glob.glob(f"{D}/_v3_audit/*.json"))
            if (d := load(f)) and (d.get("leaderboard") or [])]
    print(f"{len(recs)} records with rows\n")

    # 1. extractor version
    print(f"1. extractor version (current: {EXTRACT_VERSION})")
    ev = Counter((d.get("provenance") or {}).get("extract_version") or "none" for _, d in recs)
    for k, v in ev.most_common():
        mark = "  <- current" if k == EXTRACT_VERSION else ""
        print(f"     {k:6} {v:4}{mark}")
    stale = sum(v for k, v in ev.items() if k != EXTRACT_VERSION)
    print(f"     stale: {stale}/{len(recs)}")

    # 2. carry-forward, by source version
    print(f"\n2. judgments carried from an earlier version")
    print(f"   (carry chain: {', '.join(PRIOR_EXTRACT_VERSIONS)})")
    carried = Counter()
    for p in glob.glob(f"{D}/_llm_cache/*.json"):
        d = load(p)
        if isinstance(d, dict) and d.get("_carried_from"):
            carried[str(d["_carried_from"])] += 1
    tot = sum(carried.values())
    for k, v in carried.most_common():
        note = "" if k in PRIOR_EXTRACT_VERSIONS else "   <- NOT in the chain; will not be reused"
        print(f"     from {k:6} {v:5}{note}")
    print(f"     total {tot}")
    print(f"     Each of these is a negative judgment reused rather than re-derived. That is sound "
          f"only if\n     the run that produced it saw sound input, and nothing "
          f"here records which\n     versions did.")

    # 3. enrichment behind the rows
    print(f"\n3. records whose rows were rebuilt after a stage last ran")
    stages = [("attribution_version", "attribution_verdict", "attribution"),
              ("method_repro_version", "method_type_verified", "method/repro"),
              ("repro_repo_version", "repro_repo_verdict", "repo check")]
    for vkey, rowkey, label in stages:
        missing = behind = 0
        for _, d in recs:
            rows = [r for r in d["leaderboard"] if r.get("score")]
            if not rows:
                continue
            has = sum(1 for r in rows if r.get(rowkey) is not None)
            if not (d.get("provenance") or {}).get(vkey):
                missing += 1
            elif has < len(rows) * 0.6:
                behind += 1
        print(f"     {label:14} never run on {missing:3} records · "
              f"behind the rows on {behind:3}")

    # 4. faults sitting in the cache
    print(f"\n4. cached faults (a failure stored as if it were an answer is never retried)")
    faults = Counter()
    for p in glob.glob(f"{D}/_llm_cache/*.json"):
        d = load(p)
        if isinstance(d, dict) and d.get("_error"):
            faults[str(d["_error"])[:40]] += 1
    if faults:
        for k, v in faults.most_common(6):
            print(f"     {k:44} {v}")
    else:
        print(f"     none")

    # 5. repo verdicts by rule version
    print(f"\n5. repo verdicts by rule version (current: {REPRO_VERSION})")
    rp = load(f"{D}/_repro_by_repo.json") or {}
    rv = Counter((v or {}).get("rule_version") or "unstamped"
                 for v in rp.values() if isinstance(v, dict))
    for k, v in rv.most_common():
        mark = "  <- current" if k == REPRO_VERSION else ""
        print(f"     {k:10} {v:5}{mark}")
    old = sum(v for k, v in rv.items() if k != REPRO_VERSION)
    print(f"     would be re-judged on the next run: {old}")

    print(f"\n{'-'*66}")
    print("Nothing was changed. Re-running a stage costs money; the point of this is that the "
          "decision\nis made against these numbers rather than from memory.")


if __name__ == "__main__":
    main()
