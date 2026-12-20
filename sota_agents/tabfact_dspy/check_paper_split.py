#!/usr/bin/env python3
"""Check that the paper's 429-row SciTab test portion is the recorded one and holds none of the 80
instances the optimizer saw.

    check_paper_split.py <benchmarks/scitab/paper_test_split_429.json> <scitab_overlap_ids.json>
"""
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8")); o = json.load(open(sys.argv[2], encoding="utf-8"))
t = set(s["test_indices"]); assert len(t) == s["n_test"] == 429, (len(t), s.get("n_test"))
assert not (t & set(o["overlap_indices"])), "the paper test portion overlaps MiPROv2's optimisation ids"
