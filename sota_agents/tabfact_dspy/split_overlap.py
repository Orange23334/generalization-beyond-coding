#!/usr/bin/env python3
"""Split one run's results into the instances the optimizer saw and the others. Host side, no model call.

    split_overlap.py <scitab_test_results.json> <run>/inputs/rows.json <scitab_overlap_ids.json> <run dir>

Writes results.nonoverlap.json / results.overlap.json and inputs/rows.nonoverlap.json /
inputs/rows.overlap.json, which `score.py --subset nonoverlap|overlap` scores with the same scorer.
"""
import json, sys, pathlib
res_p, rows_p, over_p, r = sys.argv[1:5]
res = json.load(open(res_p, encoding="utf-8")); rows = json.load(open(rows_p, encoding="utf-8"))
over = set(json.load(open(over_p, encoding="utf-8"))["overlap_indices"])
idx = rows["indices"]
assert len(res) == len(idx), f"{len(res)} results vs {len(idx)} rows - refusing to split a misaligned run"
for tag, keep in (("nonoverlap", lambda i: i not in over), ("overlap", lambda i: i in over)):
    sel = [j for j, i in enumerate(idx) if keep(i)]
    if not sel:
        print(f"[split] {tag}: 0 of this run's {len(idx)} instances - nothing to score"); continue
    sub_rows = dict(rows); sub_rows["indices"] = [idx[j] for j in sel]; sub_rows["items"] = len(sel)
    sub_rows["ids"] = [rows["ids"][j] for j in sel]; sub_rows["labels"] = [rows["labels"][j] for j in sel]
    kept = set(sub_rows["indices"])   # the per-index lists must describe THIS subset, not the whole run
    for key in ("overlapping", "non_overlapping", "indices_changed_by_cleaning", "paper_test_429_in_this_run"):
        if isinstance(rows.get(key), list):
            sub_rows[key] = [i for i in rows[key] if i in kept]
    sub_rows["n_rows_changed_by_cleaning"] = len(sub_rows.get("indices_changed_by_cleaning", []))
    sub_rows["subset_of"] = rows_p
    p_r = pathlib.Path(r) / f"inputs/rows.{tag}.json"; p_x = pathlib.Path(r) / f"results.{tag}.json"
    json.dump(sub_rows, open(p_r, "w", encoding="utf-8"), indent=1)
    json.dump([res[j] for j in sel], open(p_x, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[split] {tag}: {len(sel)} instances -> {p_x}")
