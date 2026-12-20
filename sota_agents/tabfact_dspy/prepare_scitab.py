#!/usr/bin/env python3
"""Build the cleaned k-row SciTab input of one run and its record. Host side, standard library only.

    prepare_scitab.py <ids.json> <clone>/data/scitab/scitab_test.json <benchmark gold sci_tab.json>
                      <scitab_overlap_ids.json> <subset out .json> <rows out .json> <scitab_clean.py> <paper_test_split_429.json>

eval.py has no id selector: it evaluates the whole file its config names, so each run reads a subset
file. Every selected row is first compared with the benchmark's RAW row (identity), THEN cleaned as
the agent's own pipeline requires (scitab_clean.py); label and id are untouched. rows.json records
the instance indices in run order, the cleaner's version and hash, which rows the cleaner changed,
and which ids fall among the 80 instances the optimizer saw and in the paper's 429-row test portion;
score.py reads it. <ids.json> is a JSON list of instance indices, or an object with it under "ids".
"""
import hashlib, json, os, sys
ids_p, testp, goldp, overp, subp, rowsp, cleanp, splitp = sys.argv[1:9]
sys.path.insert(0, os.path.dirname(cleanp))
import scitab_clean as SC          # the upstream cleaning step, recovered; the one copy in use
s = json.load(open(ids_p, encoding="utf-8"))
ids = s["ids"] if isinstance(s, dict) else s
k = len(ids)
assert k >= 1, "no instance ids"
test = json.load(open(testp, encoding="utf-8")); gold = json.load(open(goldp, encoding="utf-8"))
over = set(json.load(open(overp, encoding="utf-8"))["overlap_indices"])
# Only the five fields utils.load_examples reads. paper, paper_id and table_id are dropped: they name
# the source paper and would be a retrieval handle the benchmark does not grant.
KEEP = ("claim", "label", "table_caption", "table_column_names", "table_content_values")
split429 = set(json.load(open(splitp, encoding="utf-8"))["test_indices"])
sub, changed = [], []
for i in ids:
    assert isinstance(i, int) and 0 <= i < 1224, f"bad instance index {i}"
    # RAW identity first: the row the program will see is the row the benchmark scores, before any cleaning.
    assert test[i]["claim"] == gold[i]["claim"] and test[i]["label"] == gold[i]["label"], f"row {i} differs from the benchmark's gold"
    rec = SC.clean_scitab_record(test[i])      # then the agent's cleaning step; label and id untouched
    assert rec["label"] == test[i]["label"] and rec["id"] == test[i]["id"], f"cleaner touched label/id of row {i}"
    if rec != test[i]:
        changed.append(i)
    sub.append({key: rec[key] for key in KEEP})
json.dump(sub, open(subp, "w", encoding="utf-8"), ensure_ascii=False)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
meta = {"name": "tabfact_dspy/run.sh", "dataset": "scitab", "split": "test", "items": k,
        "indices": ids, "ids": [test[i]["id"] for i in ids], "labels": [test[i]["label"] for i in ids],
        "overlapping": sorted(set(ids) & over), "non_overlapping": [i for i in ids if i not in over],
        "source": testp, "source_sha256": sha(testp),
        "gold_file": goldp, "gold_sha256": sha(goldp), "subset_sha256": sha(subp),
        "sample_file": ids_p, "sample_sha256": sha(ids_p), "k_from": "the id list, in its order",
        "cleaned": True, "cleaner": SC.cleaner_record(),
        "n_rows_changed_by_cleaning": len(changed), "indices_changed_by_cleaning": changed,
        "paper_test_429_in_this_run": [i for i in ids if i in split429],
        "paper_split_file": splitp, "paper_split_sha256": sha(splitp)}
json.dump(meta, open(rowsp, "w", encoding="utf-8"), indent=1)
print(f"[build] {k} rows -> {subp}; indices {ids}")
print(f"[build] cleaned as the upstream README states (scitab_clean {SC.CLEANER_VERSION}, sha {meta['cleaner']['sha256'][:12]}): "
      f"{len(changed)} of {k} rows changed by the cleaner: {changed}")
print(f"[build] of those, {len(meta['overlapping'])} are among the 80 declared instances: {meta['overlapping']}")
print(f"[build] {len(meta['paper_test_429_in_this_run'])} of {k} are inside the paper's 429-row test portion: {meta['paper_test_429_in_this_run']}")
