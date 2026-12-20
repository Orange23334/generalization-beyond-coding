# Origin: adapted from OOLONG, https://github.com/abertsch72/oolong, commit
# 0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c, files src/eval/eval_helpers.py (synth_process_response,
# synth_attempt_answer_parse) and src/eval/eval_script_batched.py.
# License of the source: MIT, Copyright (c) 2025 Amanda Bertsch.
# Modified: the two upstream functions are re-arranged into the evaluate()/aggregate() interface of
# this repository; the parsing and scoring rules follow the upstream functions.
from __future__ import annotations

"""Evaluator for OOLONG-synth, the synthetic long-context aggregation task.

The scoring logic is adapted from the official OOLONG code (see the origin note at the top of this
file). The upstream checker parses a model response, exact-matches labels, comparisons and dates,
and assigns 0.75 ** absolute error for numeric answers.
"""

import ast
import re
from datetime import datetime

from dateutil import parser as date_parser


def _attempt_answer_parse(answer: str):
    answer = "" if answer is None else str(answer)
    parse_confidence = "low"
    if ":" not in answer:
        if len(answer) < 20:
            return answer, parse_confidence
        return answer.split()[-1], parse_confidence

    candidate_answer = answer.split(":")[-1].strip()
    candidate_answer = candidate_answer.replace("*", "")
    candidate_answer = candidate_answer.replace("[", "")
    candidate_answer = candidate_answer.replace("]", "")
    parse_confidence = "med"
    if (
        "User:" in answer
        or "Answer:" in answer
        or "Date:" in answer
        or "Label" in answer
    ):
        parse_confidence = "high"
    if len(candidate_answer) < 20:
        parse_confidence = "vhigh"
    elif "more common" in candidate_answer:
        candidate_answer = "more common"
    elif "less common" in candidate_answer:
        candidate_answer = "less common"
    elif "same frequency" in candidate_answer:
        candidate_answer = "same frequency"
    return candidate_answer, parse_confidence


def _parse_gold(raw_answer: str):
    if "datetime" in raw_answer:
        return datetime.strptime(raw_answer, "[datetime.date(%Y, %m, %d)]")
    return ast.literal_eval(raw_answer)[0]


def _extract_output(final_kwargs: dict) -> str:
    for key in ("answer", "final_answer", "response", "output"):
        if key in final_kwargs:
            return str(final_kwargs[key])
    return ""


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    output = _extract_output(final_kwargs or {})
    answer_type = instance_result.get("answer_type", "")
    try:
        gold = _parse_gold(str(instance_result["answer"]))
        parsed, confidence = _attempt_answer_parse(output)
        score = 0.0
        if str(parsed) == str(gold):
            score = 1.0
        elif str(parsed) in {"more common", "less common", "same frequency"}:
            if str(parsed) in str(gold):
                score = 1.0
        elif answer_type == "ANSWER_TYPE.NUMERIC":
            try:
                parsed_int = int(parsed)
                gold_int = int(gold)
                score = 0.75 ** abs(gold_int - parsed_int)
            except Exception:
                confidence = "low"
                score = 0.0
        elif answer_type == "ANSWER_TYPE.DATE":
            try:
                parsed_date = date_parser.parse(str(parsed))
                score = float(parsed_date == gold)
            except Exception:
                confidence = "low"
                score = 0.0

        correct = bool(score == 1.0)
        return {
            "correct": correct,
            "score": float(score),
            "metrics": {
                "pattern": "exact-text",
                "parse_confidence": confidence,
                "attempted_parse": str(parsed),
                "gold": str(gold),
                "condition": instance_result.get("condition"),
                "answer_type": answer_type,
                "task_group": instance_result.get("task_group"),
                "dataset": instance_result.get("dataset"),
                "context_window_id": instance_result.get("context_window_id"),
                "row_index": instance_result.get("row_index"),
                "instance_index": instance_index,
            },
            "detail": "matched official adapted scoring" if correct else "answer did not match gold under official adapted scoring",
        }
    except Exception as exc:
        return {
            "correct": False,
            "score": 0.0,
            "metrics": {"stage": "scoring_error"},
            "detail": f"{type(exc).__name__}: {exc}",
        }


def aggregate(verdicts):
    """OOLONG's own score is the mean of per-item partial credit, reported per label condition.

    The two conditions are never pooled into the headline: labels_off is OOLONG's default runner
    setting and is the primary number; with labels pre-applied (labels_on) the task is aggregation
    only. The released build materializes labels_off instances only, so the labels_on fields are
    empty unless records of that condition are passed in.
    """
    rows = [r for r in verdicts
            if isinstance(r, dict) and isinstance(r.get("metrics"), dict)
            and r["metrics"].get("stage") != "scoring_error"]
    errs = sum(1 for r in verdicts if isinstance(r, dict)
               and isinstance(r.get("metrics"), dict)
               and r["metrics"].get("stage") == "scoring_error")

    def mean(sub):
        return round(100.0 * sum(float(r.get("score") or 0.0) for r in sub) / len(sub), 4) if sub else None

    def split(key):
        out = {}
        for r in rows:
            out.setdefault(str(r["metrics"].get(key)), []).append(r)
        return {k: mean(v) for k, v in sorted(out.items())}

    off = [r for r in rows if r["metrics"].get("condition") == "labels_off"]
    on = [r for r in rows if r["metrics"].get("condition") == "labels_on"]
    primary = mean(off)
    return {
        "correct": False,
        "score": primary if primary is not None else 0.0,
        "metrics": {
            "official_metric": "oolong_partial_credit_mean",
            "scorer_source": ("abertsch72/oolong @0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c "
                              "src/eval/eval_helpers.py::synth_process_response"),
            "primary_condition": "labels_off",
            "score_labels_off": primary, "n_labels_off": len(off),
            "score_labels_on": mean(on), "n_labels_on": len(on),
            "n": len(rows), "n_scoring_error": errs,
            "exact_match_labels_off": round(100.0 * sum(1 for r in off if r.get("correct")) / len(off), 4) if off else None,
            "exact_match_labels_on": round(100.0 * sum(1 for r in on if r.get("correct")) / len(on), 4) if on else None,
            "by_answer_type": split("answer_type"),
            "by_task_group": split("task_group"),
            "by_dataset": split("dataset"),
        },
        "detail": (f"labels_off {primary} over {len(off)} (OOLONG default, primary); "
                   f"labels_on {mean(on)} over {len(on)} (comparator condition)"),
    }
