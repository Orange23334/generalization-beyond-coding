#!/usr/bin/env python3
"""Score GSEM's MedAgentsBench records with the benchmark's own evaluator.

    score.py --benchmark medagentsbench --run <run dir> --out <scores.jsonl> [--only 0,1,2]

Reads `<run dir>/out/<i>/record.json` (the shape gsem_run.py writes: `final_answer` is the option
letter parsed from the model's "Final Answer:" line, or None) and puts each through
`benchmarks/medagentsbench/evaluator.py::evaluate` (the benchmark's official scorer, plain
`gt == pred` on the option key), then `aggregate()`, the unweighted macro over the nine subsets.
An unparsed answer scores 0 exactly as an unparsable answer of the coding agent does; the count is
reported. Beside `scores.jsonl` this writes `verdicts.jsonl` and the evaluator's aggregate,
`<scores>.aggregate.json` (for `scores.jsonl`: `scores.aggregate.json`).

An instance without a record folder has no line in `scores.jsonl`, unless `--only` names it; it is
then scored as an unanswered instance (score 0).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))                       # the repository root, for `compare`
from compare.paths import benchmark_dir                        # noqa: E402

SPEC = benchmark_dir("medagentsbench")


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="medagentsbench", choices=["medagentsbench"])
    ap.add_argument("--run", type=Path, default=None, help="the run folder run.sh wrote (records in <run>/out)")
    ap.add_argument("--records", type=Path, default=None, help="folder of <i>/record.json (default: <run>/out)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", required=True, type=Path,
                    help="scores.jsonl; verdicts.jsonl and <scores>.aggregate.json are written beside it")
    a = ap.parse_args()
    if a.records is None:
        if a.run is None:
            print("pass --run or --records", file=sys.stderr); return 2
        a.records = a.run / "out"
    A = _load(SPEC / "dataset_adapter.py", "medagentsbench_adapter")
    E = _load(SPEC / "evaluator.py", "medagentsbench_evaluator")
    idx = [int(x) for x in a.only.split(",")] if a.only else sorted(
        int(p.name) for p in a.records.iterdir() if p.is_dir() and p.name.isdigit() and (p / "record.json").is_file())
    out_dir = a.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    verdicts = []
    with (out_dir / "verdicts.jsonl").open("w", encoding="utf-8") as vf:
        for i in idx:
            rp = a.records / str(i) / "record.json"
            rec = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {"instance": i, "final_answer": None, "error": "no record.json"}
            ir = A.load_instance(i)["instance_result"]
            fk = {"answer": rec.get("final_answer")} if rec.get("final_answer") else {}
            v = E.evaluate(tempfile.mkdtemp(prefix="mab_score_"), fk, ir, instance_index=i)
            v["comparator_run"] = {k: rec.get(k) for k in ("instance", "dataset", "model", "mode", "top_k", "final_answer",
                                                            "answer_source", "retrieved_ids", "traversal_llm_calls", "elapsed_s", "error")}
            vf.write(json.dumps(v, ensure_ascii=False, default=str) + "\n"); verdicts.append(v)
            print(f"  [{i:3d}] {ir.get('dataset'):14s} pred={rec.get('final_answer')} gold={ir.get('answer_idx')} score={v['score']}", flush=True)
    agg = E.aggregate(verdicts)
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str))
    # One record per instance in the common shape of the comparison system.
    with a.out.open("w", encoding="utf-8") as sf:
        for v in verdicts:
            cr = v["comparator_run"]
            sf.write(json.dumps({"id": cr.get("instance"), "dataset": cr.get("dataset"), "score": v["score"],
                                 "correct": v["correct"], "answer": cr.get("final_answer")},
                                ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"n": len(verdicts), "score": agg.get("score"), "n_unparsed": sum(1 for v in verdicts if not v["comparator_run"].get("final_answer")),
                      "detail": str(agg.get("detail", ""))[:160]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
