#!/usr/bin/env python3
"""Write the externally-verified identity judgments into the audit records.

`resolve_external.py` settles name questions with a quote checked against a fresh fetch of the
page it came from. Those verdicts are useless sitting in a side file: the extraction stage
reads aliases off the record, so unless they land there, rows measured on `tau2-bench` keep being
attributed to tau-bench and rows measured on `OSWorld-G` keep being attributed to OSWorld.

Three lists, because the three verdicts have to act differently downstream:

  aliases_excluded  a name that means a DIFFERENT benchmark. Matching it must count against
                    identity, not for it -- this is the list that stops the contamination.
  subsets           a named split of ours. Its results are real results on this benchmark, but a
                    subset number is not comparable with a full-set one, so it is recorded and
                    flagged rather than pooled or dropped.
  aliases_attested  an official revision or a spelling of the same task set, so it identifies us.

Unverified verdicts are not written. A name the resolver could not settle stays absent from all
three lists, which leaves it exactly where it was: unknown, and treated as neither ours nor
somebody else's.
"""
import os, re, sys, json, glob
from collections import Counter
import config

D = config.D


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or '').lower())


def main():
    apply = "--apply" in sys.argv
    res = json.load(open(f"{D}/_external_resolutions.json"))
    cands = json.load(open(f"{D}/_variant_candidates.json"))
    # entity -> the benchmark whose candidate list it came from
    owner = {}
    for bench, v in cands.items():
        for x in v:
            owner.setdefault(x["name"], bench)

    by_bench = {}
    for entity, r in res.items():
        if r.get("verdict") in (None, "unresolved"):
            continue
        b = owner.get(entity)
        if not b:
            continue
        by_bench.setdefault(b, []).append((entity, r))

    counts, touched = Counter(), 0
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        rows = by_bench.get(d.get("benchmark"))
        if not rows:
            continue
        excluded = list(d.get("aliases_excluded") or [])
        subsets = list(d.get("subsets") or [])
        attested = list(d.get("aliases_attested") or [])
        prov = dict(d.get("identity_provenance") or {})
        for entity, r in rows:
            v = r["verdict"]
            rec = {"verdict": v, "quote": r.get("quote"),
                   "source": r.get("verified_against") or r.get("url"),
                   "retrieved_at": r.get("retrieved_at")}
            if v == "different_benchmark" and norm(entity) not in {norm(x) for x in excluded}:
                excluded.append(entity); counts["excluded"] += 1
            elif v == "subset_of_it" and norm(entity) not in {norm(x) for x in subsets}:
                subsets.append(entity); counts["subset"] += 1
            elif v == "same_benchmark" and norm(entity) not in {norm(x) for x in attested}:
                attested.append(entity); counts["alias"] += 1
            elif v == "not_a_benchmark":
                counts["ignored_not_a_benchmark"] += 1
                continue
            else:
                continue
            prov[entity] = rec
        if apply:
            d["aliases_excluded"] = excluded
            d["subsets"] = subsets
            d["aliases_attested"] = attested
            d["identity_provenance"] = prov
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        touched += 1
        print(f"  {d['benchmark'][:40]:42} excluded+{len([1 for e,r in rows if r['verdict']=='different_benchmark'])} "
              f"subset+{len([1 for e,r in rows if r['verdict']=='subset_of_it'])} "
              f"alias+{len([1 for e,r in rows if r['verdict']=='same_benchmark'])}")
    print(f"\n{touched} records, {dict(counts)}")
    print("dry run; pass --apply to write" if not apply else "written")


if __name__ == "__main__":
    main()
