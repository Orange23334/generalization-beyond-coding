#!/usr/bin/env python3
"""Score an AgentSPEX ELAIPBench run through the benchmark's own evaluator.

    score.py --benchmark elaipbench --run <run dir> --out <scores.jsonl>

AgentSPEX's src/benchmarks/elaipbench/run.py writes <run>/out/runs/<question_id>.json with
`question_id` (the row index of the Hugging Face dataset, which is the benchmark's instance index),
`correct_answer`, `status`, `response` (the final model text) and its own `parsed_answer`. The
benchmark evaluator vendors AgentSPEX's parse_answer verbatim and is handed `response`, so both
agents are parsed and matched by the same code; AgentSPEX's own parse is kept as a cross-check.
Gold must match (`correct_answer` == instance `answer`) or the instance is refused. A question with
no record, or a record whose status is not "completed", scores 0 and is counted. The instances
scored are those of <run>/ids.json (all materialized instances when it is absent).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

try:
    from compare import paths
except ImportError:                                   # started as a file, outside `python -m compare`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from compare import paths

SPEC = paths.benchmark_dir("elaipbench")


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["elaipbench"], default="elaipbench")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    runs = [a.run / "out" / "runs"]
    build = paths.INSTANCES / "elaipbench" / "_cmp" / "variables"     # written by compare/harness/materialize.py
    E = _load(SPEC / "evaluator.py", "elaipbench_evaluator")
    recs = {}
    for d in runs:
        for f in sorted(d.glob("*.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "question_id" in r:
                recs[int(r["question_id"])] = r
    inst = sorted(int(p.name.split("_")[1]) for p in build.glob("instance_*"))
    ids_file = a.run / "ids.json"
    if ids_file.exists():
        only = json.loads(ids_file.read_text(encoding="utf-8"))
        inst = [int(x) for x in (only["ids"] if isinstance(only, dict) else only)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    verdicts, missing, failed, refused, agree = [], 0, 0, 0, 0
    with a.out.open("w", encoding="utf-8") as vf:
        for i in inst:
            ir = json.loads((build / f"instance_{i}" / "instance_result.json").read_text(encoding="utf-8"))
            r = recs.get(i)
            run = {"system": "AgentSPEX", "instance": i, "record": r is not None}
            if r is None:
                missing += 1
                v = E.evaluate(tempfile.mkdtemp(prefix="spex_"), {}, ir, instance_index=i)
            elif str(r.get("correct_answer") or "").strip() != str(ir.get("answer") or "").strip():
                refused += 1
                v = {"correct": False, "score": 0.0, "metrics": {"stage": "refused"},
                     "detail": f"gold mismatch: AgentSPEX {r.get('correct_answer')!r} vs benchmark {ir.get('answer')!r}"}
            elif r.get("status") != "completed":
                failed += 1
                v = E.evaluate(tempfile.mkdtemp(prefix="spex_"), {}, ir, instance_index=i)
                run.update(status=r.get("status"), error=str(r.get("error"))[:200])
            else:
                v = E.evaluate(tempfile.mkdtemp(prefix="spex_"), {"response": r.get("response") or ""}, ir, instance_index=i)
                own = bool(r.get("is_correct"))
                agree += int(own == bool(v.get("correct")))
                run.update(status="completed", spex_parsed=r.get("parsed_answer"), spex_is_correct=own)
            v["comparator_run"] = run
            vf.write(json.dumps({"id": i, "score": v["score"], "correct": bool(v["correct"]),
                                 "answer": (v.get("metrics") or {}).get("parsed_answer"),
                                 "verdict": v}, ensure_ascii=False, default=str) + "\n")
            verdicts.append(v)
    agg = E.aggregate(verdicts)
    agg["comparator_run"] = {"system": "AgentSPEX", "n_instances": len(inst), "n_missing": missing, "n_failed": failed,
                             "n_refused_gold_mismatch": refused, "n_own_verdict_agrees": agree, "runs": [str(d) for d in runs]}
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({"score": agg.get("score"), **agg["comparator_run"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
