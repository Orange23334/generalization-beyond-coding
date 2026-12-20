"""Score one MatSciBench answer with MatSciBench's own rule judge.

Headline metric. Accuracy over the text-only split -- the fraction of problems upstream's
`is_correct` marks true. Per problem the quantity is:

  * NUM      -- rule_judge.judge_num_answer. Numeric comparison at rel_tol=5e-2 (grader.py
                numeric_equal), after trying an exact-expression match and a \\boxed{...} /
                leading-span extraction. Multi-answer problems require every value to match.
  * FORMULA  -- auto_judge.judge_response_with_rule, which routes to grader.math_equal and its
                sympy path.

No LLM judge is called, and that is upstream's default. auto_judge.judge_single_response says
outright that "NUM final correctness always comes from the rule judge", and the LLM judge runs
for FORMULA questions only when --llm_judge is passed, which it is not by default. Scoring here
is therefore fully deterministic: no judge model, no judge cost, and no run-to-run judge
variance to disentangle from the agent's own.

The three upstream scorer modules (_official_rule_judge.py, _official_auto_judge.py,
_official_grader.py) are not shipped in this repository; README.md says where they come from.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).parent))

import _official_rule_judge as rule                     # noqa: E402
import _official_auto_judge as auto                     # noqa: E402
from dataset_adapter import SCORER_SOURCE, SOURCE_URL   # noqa: E402

OFFICIAL_METRIC = "accuracy_text_only"
ANSWER_KEYS = ("answer", "final_answer", "prediction")


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}

    raw, used_key = None, None
    for k in ANSWER_KEYS:
        if fk.get(k) is not None:
            raw, used_key = fk[k], k
            break

    qtype = str(ir.get("type") or "NUM").upper()
    gold = str(ir.get("answer") or "")
    multiple = str(ir.get("number_of_answers") or "").lower() == "multiple"

    correct, reason, err = False, None, None
    if raw is not None and str(raw).strip():
        try:
            if qtype == "NUM":
                res = rule.judge_num_answer(str(raw), gold, multiple)
            else:
                # `_rule_judge_worker` IS the scorer; `judge_response_with_rule` only wraps it
                # in a spawned subprocess to enforce a hard timeout. The wrapper is not used here:
                # multiprocessing "spawn" re-imports __main__, and __main__ inside the task
                # container is /tests/check.py, so without the `if __name__ == "__main__"` guard
                # at its end the child would re-run the whole verifier and could write a second,
                # different score for the same FORMULA problem to /logs/verifier/reward.json.
                # The timeout the wrapper provides is already supplied by the harness's
                # verifier_timeout_sec. No scoring rule is changed by calling the worker directly.
                res = auto._rule_judge_worker(str(raw), gold, multiple)
            correct = bool(res.get("is_correct"))
            reason = str(res.get("judge_reasoning") or "")[:300]
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    else:
        reason = "Model answer is empty."

    return {
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "metrics": {
            "pattern": "matscibench-official-rule-judge",
            "scorer_source": SCORER_SOURCE,
            "source_url": SOURCE_URL,
            "headline_metric": OFFICIAL_METRIC,
            "llm_judge_used": False,
            "qid": ir.get("qid"),
            "type": qtype,
            "number_of_answers": ir.get("number_of_answers"),
            "difficulty_level": ir.get("difficulty_level"),
            "primary_category": ir.get("primary_category"),
            "source_textbook": ir.get("source"),
            "unit": ir.get("unit"),
            "ground_truth": gold,
            "raw_prediction": str(raw)[:300] if raw is not None else None,
            "answer_key_used": used_key,
            "answer_missing": raw is None,
            "judge_reasoning": reason,
            "scorer_error": err,
            "instance_index": instance_index,
        },
        "detail": (f"matscibench[{qtype}] gold={gold!r} -> {correct}"
                   + (f"  SCORER RAISED {err}" if err else "")),
    }


def _pct(vals):
    vals = [v for v in vals if v is not None]
    return round(100.0 * sum(vals) / len(vals), 4) if vals else None


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts
            if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    if not rows:
        return {"headline_metric": OFFICIAL_METRIC, "n": 0}

    groups: dict[str, dict[str, list]] = {"type": defaultdict(list),
                                          "difficulty_level": defaultdict(list),
                                          "primary_category": defaultdict(list)}
    for r in rows:
        for key in groups:
            groups[key][str(r["metrics"].get(key))].append(r)

    errs = [r for r in rows if r["metrics"].get("scorer_error")]
    out: dict[str, Any] = {
        "headline_metric": OFFICIAL_METRIC,
        "scorer_source": SCORER_SOURCE,
        "llm_judge_used": False,
        "n": len(rows),
        "accuracy_text_only": _pct([r.get("score") for r in rows]),
        "n_scorer_errors": len(errs),
    }
    for key, g in groups.items():
        out[f"by_{key}"] = {k: {"n": len(v), "accuracy": _pct([r.get("score") for r in v])}
                            for k, v in sorted(g.items())}
    if errs:
        out["scorer_errors"] = sorted({str(r["metrics"]["scorer_error"])[:120] for r in errs})
    out["comparability_note"] = (
        "accuracy_text_only covers the 1,025 problems with no image, which is the surface the "
        "benchmark's own Table 3 and the comparator both report. The 315 multimodal problems are "
        "a separate axis and are not in this number."
    )
    return out
