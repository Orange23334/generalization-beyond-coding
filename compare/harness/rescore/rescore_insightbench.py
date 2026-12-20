#!/usr/bin/env python3
"""Regrade a finished InsightBench job offline with the gpt-4o judge.

InsightBench's metric is G-Eval's soft score: the judge's top-5 log-probabilities on the rating token,
renormalised. A judge model that returns one alternative per token cannot produce it (the "soft" score
is then the integer the judge printed), so every InsightBench answer set of the paper, the coding
agent's and DataSTORM's, is graded by gpt-4o, the judge of DataSTORM's published score.

Every trial keeps what it submitted: tests/check.py writes `answer` (the parsed
/workspace/answer.json) into verifier/detail.json. So no rollout and no container is needed. This
reads each detail.json, loads that task's tests/gold.json and tests/meta.json, and calls the
benchmark's evaluator.evaluate() (benchmarks/insightbench/evaluator.py) exactly as check.py calls the
vendored copy, with the judge taken from INSIGHTBENCH_JUDGE_MODEL (and the endpoint from
OPENAI_BASE_URL / OPENAI_API_KEY).

    export INSIGHTBENCH_JUDGE_MODEL=<gpt-4o as your endpoint names it> OPENAI_BASE_URL=... OPENAI_API_KEY=...
    python -m compare.harness.rescore.rescore_insightbench <job-dir> [...] \\
        --task-path $COMPARE_WORK/tasks/insightbench --out insightbench_gpt4o_rescore.json

--dry-run checks every trial's inputs (answer present, gold and meta loaded, how many judge calls
the grading will make) and calls no judge. Job directories are given oldest first. Per task, the
trial graded is the first one that was not lost to infrastructure
(`compare/harness/rerun/lib.py:is_infra`); a later trial of the same task is not graded.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import tempfile

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from compare import paths  # noqa: E402
from compare.harness.rerun.lib import is_infra  # noqa: E402

SPEC = paths.benchmark_dir("insightbench")


def load_evaluator():
    sys.path.insert(0, str(SPEC))
    spec = importlib.util.spec_from_file_location("insightbench_evaluator", SPEC / "evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["insightbench_evaluator"] = mod
    spec.loader.exec_module(mod)
    return mod


def trials(job_dirs):
    counted = {}
    for job in job_dirs:
        for f in sorted(pathlib.Path(job).glob("*__*/verifier/detail.json")):
            trial = f.parent.parent
            task = trial.name.split("__")[0]
            if task in counted:
                continue
            try:
                result = json.loads((trial / "result.json").read_text())
            except (OSError, ValueError):
                result = {}
            if is_infra(result, str(trial)):
                continue
            counted[task] = f
    return dict(sorted(counted.items()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_dirs", nargs="+")
    ap.add_argument("--task-path", required=True, type=pathlib.Path)
    ap.add_argument("--out", default="insightbench_gpt4o_rescore.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    judge = os.environ.get("INSIGHTBENCH_JUDGE_MODEL")
    if not judge and not a.dry_run:
        sys.exit("INSIGHTBENCH_JUDGE_MODEL is required: the gpt-4o model id of your endpoint. "
                 "Without it the grading would silently use whatever evaluator.py defaults to.")
    ev = load_evaluator()
    budget = int(os.environ.get("INSIGHTBENCH_INSIGHT_BUDGET") or ev.DEFAULT_INSIGHT_BUDGET)

    found = trials(a.job_dirs)
    rows, problems, est_calls = [], [], 0
    for task, f in found.items():
        detail = json.loads(f.read_text())
        tests = a.task_path / task / "tests"
        try:
            gold = json.loads((tests / "gold.json").read_text())
            idx = json.loads((tests / "meta.json").read_text())["instance"]
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            problems.append({"task": task, "problem": f"task tests unreadable: {type(e).__name__}: {e}"})
            continue
        answer = detail.get("answer") if isinstance(detail.get("answer"), dict) else {}
        insights = answer.get("insights")
        old = (detail.get("evaluator_record") or {}).get("metrics") or {}
        n_pred = min(len(insights), budget) if isinstance(insights, list) else 0
        n_gold = old.get("n_gold_insights") or 0
        est_calls += n_pred * n_gold
        if not n_pred:
            problems.append({"task": task, "problem": "no insights list in the saved answer (scores 0 under any judge)"})
        row = {"task": task, "instance": idx, "trial": str(f.parent.parent), "n_pred_scored": n_pred,
               "n_gold": n_gold, "old_judge": old.get("judge_model"), "old_score": detail.get("reward")}
        if not a.dry_run:
            with tempfile.TemporaryDirectory() as ws:
                record = ev.evaluate(ws, answer, gold, instance_index=idx)
            row.update(score=record.get("score"), judge=judge, record=record)
            print(f"  {task}: {row['old_score']} ({row['old_judge']}) -> {record.get('score')} ({judge})", flush=True)
        rows.append(row)

    out = {"judge": judge, "insight_budget": budget, "n_trials": len(rows), "problems": problems,
           "estimated_judge_calls": est_calls, "dry_run": a.dry_run}
    if not a.dry_run and hasattr(ev, "aggregate"):
        out["aggregate"] = ev.aggregate([r["record"] for r in rows])
    out["trials"] = rows
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=repr))
    print(json.dumps({k: out[k] for k in ("judge", "insight_budget", "n_trials", "estimated_judge_calls")}
                     | {"problems": len(problems)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
