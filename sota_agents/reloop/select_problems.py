#!/usr/bin/env python3
"""Select the IndustryOR problems of one ReLoop run. Host side, standard library only, no model call.

    select_problems.py <ids.json> <clone>/data/IndustryOR_fixedV2.jsonl <instances dir> <subset out .jsonl>

run_ablation.py runs every record of the file it is given, so a run on a sample needs a subset
file. Benchmark instances and ReLoop's records are matched by `problem_id` (ReLoop's `id`) and the
match is checked by GOLD VALUE: the two numberings start at different values, so a selection by
position would pick other problems. Two lines of the released file end with a trailing comma (it
was split out of a JSON array); it is stripped before parsing, as ReLoop's own loader does, or two
of the 100 problems would be dropped silently.

Prints, on its last line, the file to hand to run_ablation.py: the released file itself when every
record is selected (the full-set run of the paper), otherwise the subset written here. Keep the
file name: run_ablation.py chooses its tolerance (1e-6) from the name of the dataset file.
<ids.json> is a JSON list of instance indices, or an object with that list under "ids".
"""
import json
import os
import sys

ids_p, data_p, build_p, out_p = sys.argv[1:5]
s = json.load(open(ids_p, encoding="utf-8"))
ids = [int(i) for i in (s["ids"] if isinstance(s, dict) else s)]
assert ids, "no instance ids"

records = []
for line in open(data_p, encoding="utf-8"):
    line = line.strip()
    if not line or line in {"[", "]"}:
        continue
    if line.endswith(","):
        line = line[:-1]
    records.append(json.loads(line))
by_id = {str(r["id"]): r for r in records}
assert len(by_id) == len(records), "duplicate problem ids in the released file"

wanted = set()
for i in ids:
    ir = json.load(open(os.path.join(build_p, f"instance_{i}", "instance_result.json"), encoding="utf-8"))
    pid = str(ir["problem_id"])
    assert pid in by_id, f"instance_{i}: problem_id {pid} is not in {data_p}"
    gold, theirs = float(ir["ground_truth"]), float(by_id[pid]["en_answer"])
    assert abs(theirs - gold) <= 1e-6 * max(1.0, abs(gold)), \
        f"instance_{i} (problem_id {pid}): gold {gold} differs from the released file's {theirs}"
    wanted.add(pid)
assert len(wanted) == len(ids), "the id list names an instance twice"

if len(wanted) == len(records):
    print(f"[select] all {len(records)} problems: the released file is used as it is")
    print(data_p)
else:
    assert "IndustryOR" in os.path.basename(out_p), "the subset file name must contain 'IndustryOR'"
    with open(out_p, "w", encoding="utf-8") as fh:
        for r in records:                      # the order of the released file
            if str(r["id"]) in wanted:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[select] {len(wanted)} of {len(records)} problems -> {out_p}")
    print(out_p)
