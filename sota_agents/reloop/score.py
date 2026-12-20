#!/usr/bin/env python3
"""Score a ReLoop run on IndustryOR through the benchmark's own evaluator.

    score.py --benchmark industryor --run <run dir> --out <scores.jsonl>

ReLoop's run_ablation.py writes ablation_report.csv (here <run>/out/ablation_report.csv) with one row
per problem: problem_id, ground_truth, cot_obj / l1_obj / l2_obj / final_obj (the objective after each
verification layer), its own pass flags, runtime_s and its token counts. `final_obj` (CoT+ReLoop, the
column of ReLoop's paper) is handed to the benchmark evaluator as `objective`, which applies ReLoop's
pass_check at eps=1e-6 against the pinned answer key and, beside it, the current release of the
dataset. Alignment: benchmark instance i carries `problem_id`; the row with that problem_id must have
`ground_truth` equal to the instance's `ground_truth`, or it is refused. The CoT-only objective is
kept in the verdict so "the repair layers changed nothing" stays visible. The instances scored are
those of <run>/ids.json (all materialized instances when it is absent).
"""
from __future__ import annotations

import argparse
import csv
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

SPEC = paths.benchmark_dir("industryor")


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["industryor"], default="industryor")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    report = [a.run / "out" / "ablation_report.csv"]
    build = paths.INSTANCES / "industryor" / "_cmp" / "variables"     # written by compare/harness/materialize.py
    E = _load(SPEC / "evaluator.py", "industryor_evaluator")
    rows = {}
    for f in report:
        with f.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                rows[str(r["problem_id"])] = r                           # last row per problem wins
    inst = sorted(int(p.name.split("_")[1]) for p in build.glob("instance_*"))
    ids_file = a.run / "ids.json"
    if ids_file.exists():
        only = json.loads(ids_file.read_text(encoding="utf-8"))
        inst = [int(x) for x in (only["ids"] if isinstance(only, dict) else only)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    verdicts, missing, refused, unchanged = [], 0, 0, 0
    with a.out.open("w", encoding="utf-8") as vf:
        for i in inst:
            ir = json.loads((build / f"instance_{i}" / "instance_result.json").read_text(encoding="utf-8"))
            pid = str(ir.get("problem_id")); r = rows.get(pid)
            run = {"system": "ReLoop", "instance": i, "problem_id": pid, "record": r is not None}
            if r is None:
                missing += 1
                v = E.evaluate(tempfile.mkdtemp(prefix="reloop_"), {}, ir, instance_index=i)
            elif _f(r.get("ground_truth")) is None or abs(_f(r["ground_truth"]) - float(ir["ground_truth"])) > 1e-6 * max(1.0, abs(float(ir["ground_truth"]))):
                refused += 1
                v = {"correct": False, "score": 0.0, "metrics": {"stage": "refused"},
                     "detail": f"gold mismatch: ReLoop {r.get('ground_truth')!r} vs benchmark {ir.get('ground_truth')!r}"}
            else:
                fin = _f(r.get("final_obj"))
                v = E.evaluate(tempfile.mkdtemp(prefix="reloop_"), {"objective": fin} if fin is not None else {}, ir, instance_index=i)
                cot = _f(r.get("cot_obj"))
                unchanged += int(cot is not None and fin is not None and cot == fin)
                run.update(final_obj=fin, cot_obj=cot, l1_obj=_f(r.get("l1_obj")), l2_obj=_f(r.get("l2_obj")),
                           repair_changed_answer=(cot is not None and fin is not None and cot != fin),
                           reloop_pass_1e4=r.get("final_pass_1e4"), reloop_pass_1e2=r.get("final_pass_1e2"),
                           runtime_s=_f(r.get("runtime_s")), prompt_tokens=_f(r.get("prompt_tokens")),
                           completion_tokens=_f(r.get("completion_tokens")))
            v["comparator_run"] = run
            vf.write(json.dumps({"id": i, "score": v["score"], "correct": bool(v["correct"]),
                                 "answer": run.get("final_obj"), "verdict": v},
                                ensure_ascii=False, default=str) + "\n")
            verdicts.append(v)
    agg = E.aggregate(verdicts)
    agg["comparator_run"] = {"system": "ReLoop", "n_instances": len(inst), "n_missing": missing,
                             "n_refused_gold_mismatch": refused, "n_final_equals_cot": unchanged,
                             "reports": [str(f) for f in report]}
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str))
    m = agg.get("metrics", {})
    print(json.dumps({"score": agg.get("score"), "accuracy_vs_current_release": m.get("accuracy_vs_current_release"),
                      **agg["comparator_run"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
