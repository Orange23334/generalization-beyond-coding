#!/usr/bin/env python3
"""Recompute the instances shared by SciTab and the optimizer's hybrid sets, and compare with the record.

    check_overlap.py <scitab_overlap_ids.json> <clone>/data/scitab/scitab_test.json
                     <clone>/data/hybrid/hybrid_train.json <clone>/data/hybrid/hybrid_dev.json <benchmark gold sci_tab.json>

MIPROv2 optimizes on hybrid_train, 40 instances of which are among the 1,224 both agents are scored
on; hybrid_dev adds 40 more (loaded by optimise.py and not used). The record is not trusted: it is
recomputed from the data files, so an edited record or a changed data file stops the run. The first
check is that the clone's copy of SciTab is row for row the benchmark's file (id, claim, label).
"""
import json, sys
rec, testp, trp, dvp, goldp = sys.argv[1:6]
rec = json.load(open(rec, encoding="utf-8"))
test = json.load(open(testp, encoding="utf-8")); gold = json.load(open(goldp, encoding="utf-8"))
assert len(test) == len(gold) == 1224, (len(test), len(gold))
for i in range(1224):
    assert test[i]["id"] == gold[i]["id"] and test[i]["claim"] == gold[i]["claim"] and test[i]["label"] == gold[i]["label"], i
pos = {r["id"]: i for i, r in enumerate(test)}
tr = sorted(pos[r["id"]] for r in json.load(open(trp, encoding="utf-8")) if r["id"] in pos)
dv = sorted(pos[r["id"]] for r in json.load(open(dvp, encoding="utf-8")) if r["id"] in pos)
assert tr == rec["overlap_indices_train"], "hybrid_train overlap moved"
assert dv == rec["overlap_indices_dev"], "hybrid_dev overlap moved"
union = sorted(set(tr) | set(dv))
assert union == rec["overlap_indices"] and len(union) == 80, (len(union), len(rec["overlap_indices"]))
assert rec["non_overlap_indices"] == [i for i in range(1224) if i not in set(union)]
assert len(rec["non_overlap_indices"]) == 1144
print(f"[declare] MiPROv2's optimisation sets overlap the scored 1,224 at {len(tr)} (hybrid_train) "
      f"+ {len(dv)} (hybrid_dev) = {len(union)} instances; {len(rec['non_overlap_indices'])} do not.")
print("[declare] overlapping indices:", ",".join(str(i) for i in union))
