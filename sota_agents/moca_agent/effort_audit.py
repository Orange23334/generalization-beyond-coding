#!/usr/bin/env python3
"""Check, from the usage meter's log, that every metered call of a run carried reasoning_effort=medium.

    effort_audit.py <usage.jsonl> <audit out .json>

effort_guard.py proves what the client WOULD send; this proves what it DID send: the meter records
req_params.reasoning_effort for every /chat/completions call. Exit status 1 when a call carried
another value: such a run is not at the operating point of the comparison.
"""
import collections, json, os, sys
src, out = sys.argv[1], sys.argv[2]
counts = collections.Counter(); n = 0
if os.path.exists(src):
    for line in open(src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        n += 1
        counts[str((d.get("req_params") or {}).get("reasoning_effort"))] += 1
ok = n > 0 and set(counts) == {"medium"}
rep = {"metered_calls": n, "reasoning_effort_counts": dict(counts), "all_medium": bool(ok),
       "verdict": ("pinned: every metered call carried reasoning_effort=medium" if ok
                   else "no metered calls to audit" if n == 0
                   else "NOT PINNED - see reasoning_effort_counts")}
json.dump(rep, open(out, "w", encoding="utf-8"), indent=1)
print("[effort]", json.dumps(rep))
sys.exit(1 if (n and not ok) else 0)
