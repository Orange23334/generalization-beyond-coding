# Third-party content: the function `pass_check` below is adapted (modified: default tolerance
# argument, no type annotations) from ReLoop, https://github.com/junbolian/ReLoop,
# commit 176a79072312db335aaab5169301d98d118a2380, file run_ablation.py.
# License of ReLoop: "ReLoop Research and Education License, Version 1.0" (the LICENSE file of that
# repository; its README names MIT). The license asks that copies carry its copyright notice and
# its text, which follow.
#
#   ReLoop Research and Education License
#   Version 1.0
#
#   Copyright (c) 2025 Junbo Jacob Lian and contributors
#
#   Permission is granted to any person obtaining a copy of this repository
#   and its associated files (the "Software") to use, copy, modify, merge,
#   publish, distribute, and sublicense the Software, for any purpose,
#   including research, teaching, and commercial applications, subject to
#   the conditions below.
#
#   1. Attribution
#      Any copy or substantial portion of the Software must include:
#      - the above copyright notice, and
#      - this license text,
#      so that recipients know the original source and terms.
#
#   2. No endorsement
#      You may not use the names of the authors or contributors to endorse
#      or promote derived products without explicit written permission.
#
#   3. No warranty
#      The Software is provided "as is", without any guarantees or promises
#      of correctness, performance, or fitness for a particular purpose.
#      To the maximum extent permitted by law, the authors and contributors
#      are not liable for any claim, damages, or other liability, whether
#      in an action of contract, tort, or otherwise, arising from, out of,
#      or in connection with the Software or the use or other dealings in
#      the Software.
#
#   By using the Software, you agree to be bound by the terms of this
#   license.
"""Grader for IndustryOR: ReLoop's tolerance rule, at its epsilon for this benchmark.

Neither ORLM nor OptMATH ships a checker at eps=1e-6; ReLoop does. From
github.com/junbolian/ReLoop, run_ablation.py:

    TOL_STRICT = 1e-4                                   # RetailOpt default
    CROSS_BENCHMARK_DATASETS = {"IndustryOR", "MAMO_ComplexLP", "MAMO_EasyLP"}   # -> 1e-6
    def pass_check(pred, truth, tol):
        if truth is None: ...
        if truth == 0: return abs(pred) < tol
        return abs(pred - truth) / max(abs(truth), 1e-12) < tol

IndustryOR is in CROSS_BENCHMARK_DATASETS, so the epsilon is 1e-6 relative. It is reproduced here
exactly, because at 1e-4 versus 1e-6 a two-decimal rounding difference flips the verdict on an
objective value in the tens of thousands.

The agent is asked for both a mathematical model and runnable code, which is what the benchmark's
own TEMPLATE_q2mc_en demands ("Build a mathematical model and corresponding python code"). Only the
objective value is scored; the model and the program are collected because the official task
produces them.
"""
from __future__ import annotations
import re
from typing import Any, Iterable, Mapping

SCORER_SOURCE = ("junbolian/ReLoop @176a79072312db335aaab5169301d98d118a2380 "
                 "run_ablation.py::pass_check with CROSS_BENCHMARK_DATASETS epsilon 1e-6")
TOL = 1e-6

def pass_check(pred, truth, tol=TOL) -> bool:
    if pred is None or truth is None: return False
    if truth == 0: return abs(pred) < tol
    return abs(pred - truth) / max(abs(truth), 1e-12) < tol

def _num(v: Any):
    if v is None: return None
    if isinstance(v, (int, float)): return float(v)
    s = str(v).strip().replace(",", "").replace("$", "")
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    try: return float(m.group(0)) if m else None
    except Exception: return None

def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result or {}
    gt = ir.get("ground_truth")
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}
    raw = next((fk[k] for k in ("objective", "solution", "answer", "final_answer")
                if fk.get(k) is not None), None)
    pred = _num(raw)
    ok = pass_check(pred, gt)
    gt_cur = ir.get("ground_truth_current")
    ok_cur = pass_check(pred, gt_cur) if gt_cur is not None else None
    return {"correct": bool(ok), "score": 1.0 if ok else 0.0,
            "metrics": {"pattern": "reloop-pass-check-1e-6", "scorer_source": SCORER_SOURCE,
                        "tolerance": TOL, "ground_truth": gt, "predicted": pred,
                        "ground_truth_current": gt_cur, "correct_current": ok_cur,
                        "ground_truth_drifted": bool(ir.get("ground_truth_drifted")),
                        "raw_prediction": str(raw)[:200] if raw is not None else None,
                        "has_math_model": bool(str(fk.get("math_model") or "").strip()),
                        "has_code": bool(str(fk.get("python_code") or "").strip()),
                        "problem_id": ir.get("problem_id"), "instance_index": instance_index},
            "detail": (f"pass_check(pred={pred}, truth={gt}, tol={TOL}) -> "
                       f"{'pass' if ok else 'fail'}")}

def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    n = len(rows) or 1
    acc = 100.0*sum(1 for r in rows if r.get("correct"))/n
    cur = [r for r in rows if r["metrics"].get("correct_current") is not None]
    acc_cur = 100.0*sum(1 for r in cur if r["metrics"]["correct_current"])/(len(cur) or 1)
    return {"correct": False, "score": round(acc, 4),
            "metrics": {"official_metric": "execution_accuracy_at_1e-6", "scorer_source": SCORER_SOURCE,
                        "accuracy": round(acc, 4), "n": len(rows),
                        # Secondary key: the benchmark's later Hugging Face release, which rewrote
                        # ten answers after ReLoop was evaluated. It is reported beside the headline
                        # and is not comparable to ReLoop's published score.
                        "accuracy_vs_current_release": round(acc_cur, 4) if cur else None,
                        "n_scored_vs_current_release": len(cur),
                        "n_rows_where_keys_disagree": sum(
                            1 for r in rows if r["metrics"].get("ground_truth_drifted")),
                        "n_with_math_model": sum(1 for r in rows if r["metrics"].get("has_math_model")),
                        "n_with_code": sum(1 for r in rows if r["metrics"].get("has_code")),
                        "n_unparseable": sum(1 for r in rows if r["metrics"].get("predicted") is None)},
            "detail": f"execution accuracy {acc:.2f} over {len(rows)} at relative tolerance {TOL}"}
