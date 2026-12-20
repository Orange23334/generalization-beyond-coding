#!/usr/bin/env python3
"""Write the gold-stripped inputs of an Earth-Agent run.

    strip_gold.py <benchmark dir> <source cache> <out dir> <ids, comma-separated>

<benchmark dir> is benchmarks/earthbench (its dataset_adapter.py is copied); <source cache> is the
folder in which that adapter keeps the files it fetched ($COMPARE_WORK/datasets/earthbench).

Earth-Agent's tools open files by a MODEL-SUPPLIED path, so anything mounted into the sandbox is
reachable by a tool call. The runner needs the question text and the index -> questionN mapping,
and both live in files that also carry the answers. This script writes copies without them:
  * question.json minus every evaluation[i].gt_answer and minus dialogs (the expert dialogue);
  * extracted_tool_calls_GT.json reduced to [{"question_index": "questionN"} x 247] in the original
    order -- enough for the dataset adapter's length checks and its positional index -> question
    map, with final_answer and the expert tool_calls removed. load_instance then reports
    ground_truth "".
Layout written: <out>/question.json (mounted over the clone's own copy) and <out>/spec/: a copy of
dataset_adapter.py, the stripped source cache as <out>/spec/source_cache/earthbench/, and a two-line
stand-in <out>/spec/compare/paths.py. The adapter asks `compare.paths` for the dataset folder; in
the sandbox the repository is not mounted, and with <out>/spec on the module path the stand-in
points the adapter at the stripped cache.
"""
import json, shutil, sys, pathlib
spec, src, out, ids = (pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]),
                       [int(x) for x in sys.argv[4].split(",")])
C, REV = "ca1dfaef7506", "49ce6b784c03"
gh = src / "github" / C
q = json.loads((gh / "question.json").read_text(encoding="utf-8"))
gt = json.loads((gh / "extracted_tool_calls_GT.json").read_text(encoding="utf-8"))
assert len(q) == 248 and len(gt) == 247, (len(q), len(gt))
rq = {}
for k, rec in q.items():
    # Refuse rather than guess if upstream's shape ever changes: an unknown field could carry the key.
    assert set(rec) == {"tools", "files", "dialogs", "choices", "evaluation"}, (k, sorted(rec))
    for e in rec["evaluation"]:
        assert set(e) <= {"question", "data", "metric", "type", "gt_answer"}, (k, sorted(e))
    rq[k] = {"tools": rec["tools"], "files": rec["files"], "choices": rec["choices"],
             "evaluation": [{kk: vv for kk, vv in e.items() if kk != "gt_answer"} for e in rec["evaluation"]]}
    for a, b in zip(rec["evaluation"], rq[k]["evaluation"]):
        for kk in ("question", "data", "metric", "type"):      # every field the query is built from
            assert a.get(kk) == b.get(kk)
blob = json.dumps(rq, ensure_ascii=False)
assert "gt_answer" not in blob and "whitelist" not in blob and "dialogs" not in blob
rgt = json.dumps([{"question_index": g["question_index"]} for g in gt])
assert "final_answer" not in rgt and "tool_calls" not in rgt
cache = out / "spec/source_cache/earthbench"
(cache / "github" / C).mkdir(parents=True, exist_ok=True)
(cache / "hf_tree" / REV).mkdir(parents=True, exist_ok=True)
(cache / "github" / C / "question.json").write_text(blob, encoding="utf-8")
(cache / "github" / C / "extracted_tool_calls_GT.json").write_text(rgt, encoding="utf-8")
(out / "question.json").write_text(blob, encoding="utf-8")     # mounted over the clone's own copy
shutil.copyfile(spec / "dataset_adapter.py", out / "spec/dataset_adapter.py")
for i in ids:                                                  # file listings only (names + sizes), no gold
    n = gt[i]["question_index"].replace("question", "")
    shutil.copyfile(src / "hf_tree" / REV / f"question{n}.json",
                    cache / "hf_tree" / REV / f"question{n}.json")
(out / "spec/compare").mkdir(parents=True, exist_ok=True)
(out / "spec/compare/__init__.py").write_text("", encoding="utf-8")
(out / "spec/compare/paths.py").write_text(
    "from pathlib import Path\nDATASETS = Path(__file__).resolve().parents[1] / \"source_cache\"\n", encoding="utf-8")
print(f"[inputs] gold-stripped inputs written to {out}")
