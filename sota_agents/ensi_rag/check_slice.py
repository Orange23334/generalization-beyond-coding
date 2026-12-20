#!/usr/bin/env python3
"""Check the offline OOLONG slice of one EnSI-RAG run and record what each query must select. Host side.

    check_slice.py <slice .jsonl> <sha256 or ""> <ids.json> <run dir> <instances dir>

The slice is the output of upstream's step 0 for the first 192 queries of the test split at context
length 262144 (prepare_slice.sh). `--start i` over it must select the same query as over the
dataset stream: every row has the one context length and row i carries selected_query_index i.
The draw and the data must agree: for every id of the run, row i of the slice is compared with
instance i of the benchmark folder. Writes <run dir>/inputs/source_split_index.json (step 0
rewrites that field to the line index when it reads a local file, so the true values are kept
here) and <run dir>/inputs/expected_selection.json (what selcheck.py verifies inside the container
before a query is paid for). <ids.json> is a JSON list of instance indices, or an object with it
under "ids".
"""
import hashlib, json, os, sys
path, want_sha, ids_p, run_dir, build_p = sys.argv[1:6]
s = json.load(open(ids_p, encoding="utf-8"))
ids = [int(i) for i in (s["ids"] if isinstance(s, dict) else s)]
h = hashlib.sha256()
rows = 0
lens = set()
bad = []
ssi = {}
byline = {}
want = set(ids)
with open(path, "rb") as fh:
    for i, raw in enumerate(fh):
        h.update(raw)
        d = json.loads(raw)
        rows += 1
        lens.add(d.get("context_len"))
        if d.get("selected_query_index") != i:
            bad.append(i)
        ssi[i] = d.get("source_split_index")
        if i in want:
            byline[i] = {"id": d.get("id"), "context_window_id": str(d.get("context_window_id")),
                         "context_len": d.get("context_len"), "task_group": d.get("task_group"),
                         "answer_type": d.get("answer_type"), "dataset": d.get("dataset")}
if want_sha:
    assert h.hexdigest() == want_sha, f"slice sha256 {h.hexdigest()} != pinned {want_sha}"
assert rows == 192, f"slice has {rows} rows, not the benchmark's 192-query evaluation scope"
assert lens == {262144}, f"slice context_len values are {lens}, not {{262144}}"
assert not bad, f"rows whose selected_query_index is not the line index: {bad[:5]}"
for q in sorted(want):
    assert 0 <= q < rows, f"query {q} is outside the 192-query slice"
# THE DRAW AND THE DATA MUST AGREE. If the offline slice were a different universe from the
# benchmark's instances, this is where it shows.
for q in sorted(want):
    ir = json.load(open(os.path.join(build_p, f"instance_{q}", "instance_result.json"), encoding="utf-8"))
    for key in ("id", "context_window_id", "context_len", "task_group", "answer_type", "dataset"):
        assert str(ir.get(key)) == str(byline[q][key]), (
            f"query {q}: the benchmark instance says {key}={ir.get(key)!r}, the slice says {byline[q][key]!r}")
os.makedirs(os.path.join(run_dir, "inputs"), exist_ok=True)
with open(os.path.join(run_dir, "inputs", "source_split_index.json"), "w") as out:
    json.dump({"note": "true source_split_index of the dataset stream per selected_query_index; step 0 rewrites this "
                       "field to the line index when dataset.local_jsonl is used",
               "source": path, "sha256": h.hexdigest(),
               "map": {str(q): ssi[q] for q in sorted(want)}}, out, indent=2)
# What step 0 MUST select for each id, checked inside the container before that query is paid for.
with open(os.path.join(run_dir, "inputs", "expected_selection.json"), "w") as out:
    json.dump({str(q): byline[q] for q in sorted(want)}, out, indent=2)
print(f"[slice] {rows} rows, sha256 {h.hexdigest()[:12]}, ids {','.join(str(i) for i in ids)} in range and equal to the "
      f"benchmark's instances; true source_split_index recorded")
