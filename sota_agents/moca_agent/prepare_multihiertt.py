#!/usr/bin/env python3
"""Build the gold-free MultiHiertt input of one MoCA-Agent run. Host side, standard library only, no model call.

    prepare_multihiertt.py <ids.json> <dev.json> <instances dir> <mocafin/data.py> <subset out> <goldmap out> <sentinel>

MoCA executes model-written Python, so the run takes place in a container that sees no gold answer.
mocafin.evaluate has no id selector (only --max_samples, a prefix), so the run reads a subset file
written here: the selected rows of the development split, in the order of <ids.json>, carrying only
{uid, paragraphs, tables, qa{question, answer}} with the answer replaced by a sentinel.
load_multihiertt drops any row whose answer is None or "" and raises if that empties the file, so the
field cannot be blanked: it has to be a non-empty sentinel. The real answers go to <goldmap out>,
which must lie outside every mount of the container; rehydrate_multihiertt.py puts them back after
the run.

<ids.json> is a JSON list of instance indices (positions in dev.json, the numbering of the benchmark
folder), or an object with that list under "ids".
"""
import importlib.util, json, os, sys
ids_p, dev_p, build_p, data_py, out_p, gold_p, sentinel = sys.argv[1:8]

# mocafin/data.py imports nothing relative, so its own loader is loaded standalone (no
# mocafin/__init__ -> agent -> openai chain) and used as the oracle: the subset must produce
# byte-identical question/table/context to the real dev.json for these uids, or the model would not
# be seeing the benchmark's real input.
spec = importlib.util.spec_from_file_location("moca_data_standalone", data_py)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
load_multihiertt = mod.load_multihiertt

s = json.load(open(ids_p, encoding="utf-8"))
ids = s["ids"] if isinstance(s, dict) else s
k = len(ids)
assert k >= 1, "no instance ids"

dev = json.load(open(dev_p, encoding="utf-8"))
assert len(dev) == 1044, f"dev.json has {len(dev)} entries, not 1044"

# Index alignment is asserted, not assumed: dev.json position i must be the benchmark's instance_i.
for i in ids:
    assert isinstance(i, int) and 0 <= i < len(dev), f"bad instance index {i}"
    ir = json.load(open(os.path.join(build_p, f"instance_{i}", "instance_result.json"), encoding="utf-8"))
    assert str(ir["uid"]) == str(dev[i]["uid"]), f"instance_{i} uid {ir['uid']} != dev.json[{i}] uid {dev[i]['uid']}"

subset, gold = [], {}
for i in ids:
    e = dev[i]
    qa = e["qa"]
    assert isinstance(qa, dict), f"instance_{i}: qa is not a dict"
    a = qa.get("answer")
    assert a not in (None, ""), f"instance_{i}: no gold in dev.json, the loader would drop it"
    gold[str(e["uid"])] = str(a)
    # Only what load_multihiertt reads: uid, paragraphs, tables, qa.question, qa.answer.
    # Dropped: qa.program, qa.text_evidence, qa.table_evidence (gold derivation and supporting
    # facts), qa.question_type, and table_description (unused by the loader).
    subset.append({"uid": e["uid"], "paragraphs": e["paragraphs"], "tables": e["tables"],
                   "qa": {"question": qa["question"], "answer": sentinel}})

with open(out_p, "w", encoding="utf-8") as fh:
    json.dump(subset, fh, ensure_ascii=False)
fd = os.open(gold_p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    json.dump({"row": "multihiertt", "sentinel": sentinel, "instance_ids": ids, "gold_by_uid": gold}, fh, ensure_ascii=False, indent=1)

# 1. structural: nothing but the five permitted keys survived, and every answer is the sentinel.
again = json.load(open(out_p, encoding="utf-8"))
assert len(again) == k
for e in again:
    assert set(e) == {"uid", "paragraphs", "tables", "qa"}, sorted(e)
    assert set(e["qa"]) == {"question", "answer"}, sorted(e["qa"])
    assert e["qa"]["answer"] == sentinel
# 2. behavioural: the model's input is unchanged for these uids.
full = {x["id"]: x for x in load_multihiertt(dev_p)}
sub = load_multihiertt(out_p)
assert len(sub) == k, f"the loader read {len(sub)} samples from the subset, not {k}"
for x in sub:
    f = full[x["id"]]
    for field in ("question", "table", "context"):
        assert x[field] == f[field], f"{x['id']}: {field} differs from the real dev.json"
    assert x["gold_answer"] == sentinel
print(f"[build] {k} items, gold-free, loader-verified identical inputs; instance ids {ids}")
print(f"[build] uids {[x['id'] for x in sub]}")
print(f"[build] real golds -> {gold_p} (outside every mount)")
