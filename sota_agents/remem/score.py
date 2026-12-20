"""Score a REMem-I run on Test of Time on the host, with the benchmark's own evaluator (no model call).

    score.py --benchmark test_of_time --run <dir> --out <scores.jsonl>

For each dataset row in <dir>/indices.json it reads REMem's prediction from
<dir>/outputs/tot_semantic/tot_semantic_<row>/*/rag_results_agent_max_step_5.json (query_solutions[0]
.predicted_answer), takes the gold from the benchmark's dataset_adapter, and grades with
benchmarks/test_of_time/evaluator.py::evaluate (REMem's own exact match, no strip): the instrument the
coding agent is graded by. A row with no prediction file is scored wrong and listed.

Output: one JSON object per instance with `id`, `score`, `correct`, `answer` (the prediction), `gold`,
`prediction_file` and the evaluator's `metrics`; the summary is written beside it as
<scores>.aggregate.json.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from compare import paths  # noqa: E402

SPEC = str(paths.benchmark_dir("test_of_time"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--run", required=True, dest="run_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.benchmark != "test_of_time":
        sys.exit(f"this recipe scores the benchmark test_of_time, not {a.benchmark!r}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ad = _load("tot_spec_adapter", f"{SPEC}/dataset_adapter.py")
    ev = _load("tot_spec_evaluator", f"{SPEC}/evaluator.py")
    rows = json.load(open(os.path.join(a.run_dir, "indices.json")))
    verdicts, missing = [], []
    for i in rows:
        files = sorted(glob.glob(os.path.join(a.run_dir, "outputs", "tot_semantic", f"tot_semantic_{i}", "*",
                                              "rag_results_agent_max_step_5.json")))
        pred = None
        if files:
            r = json.load(open(files[-1]))
            qs = r.get("query_solutions") or []
            pred = (qs[0] or {}).get("predicted_answer") if qs else (r.get("sample") or {}).get("predicted_answer")
        if pred is None:
            missing.append(i)
        inst = ad.load_instance(int(i))
        v = ev.evaluate(None, {"answer": "" if pred is None else str(pred)}, inst["instance_result"],
                        instance_index=int(i))
        verdicts.append({"id": int(i), "score": v["score"], "correct": v["correct"], "answer": pred,
                         "gold": v["metrics"]["gold"], "prediction_file": files[-1] if files else None,
                         "metrics": v["metrics"]})
    with open(a.out, "w") as f:
        for v in verdicts:
            f.write(json.dumps(v) + "\n")
    agg = ev.aggregate(verdicts)
    summary = {"n": len(verdicts), "n_correct": sum(1 for v in verdicts if v["correct"]),
               "exact_match": agg["metrics"]["exact_match"], "rows_without_prediction": missing,
               "scorer": "benchmarks/test_of_time/evaluator.py::evaluate (REMem @d87840be EM, no strip)",
               "run_dir": a.run_dir}
    json.dump(summary, open(os.path.splitext(a.out)[0] + ".aggregate.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
