"""Evaluator for public validation instances.

The upstream repository at https://github.com/yale-nlp/FinanceMath commit
bdddc58655947475da852e241b96a7dbd1478742 evaluates validation answers with
``utils/evaluation_utils.py:get_acc`` and reports accuracy in
``evaluation.py``. This module adapts the same numeric normalization and
tolerance rule for scoring one answer at a time. It is our adaptation, not a
copy of the upstream file; the FinanceMath GitHub repository states no license
and the dataset card states MIT. Public test answers are withheld by the
authors, so generated instances use validation.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any


def _within_eps(pred: float, gt: float) -> bool:
    eps = abs(gt) * 0.0015
    return gt - eps <= pred <= gt + eps


def _round_up_to_decimal(number: float, decimals: int) -> float:
    factor = 10 ** decimals
    return math.ceil(number * factor) / factor


def _compare_two_numbers(pred: Any, gt: Any) -> bool:
    if not isinstance(pred, (int, float)) or isinstance(pred, bool):
        return False
    p = float(pred)
    g = float(gt)
    v1, v2 = max(abs(g), abs(p)), min(abs(g), abs(p))
    if v1 != 0 and v2 != 0 and math.log10(v1 / v2).is_integer():
        return True
    if v2 <= v1 / 50 and _within_eps(v2 * 100, v1):
        return True
    if v2 <= v1 / 500 and _within_eps(v2 * 1000, v1):
        return True
    if v2 <= v1 / 50000 and _within_eps(v2 * 100000, v1):
        return True
    if _round_up_to_decimal(v1, 3) == _round_up_to_decimal(v2, 3):
        return True
    return _within_eps(p, g)


def _normalize(prediction: Any) -> Any:
    if not isinstance(prediction, str):
        return prediction
    text = prediction.strip().rstrip(".")
    for token in ["£", "€", "¥", "million", "billion", "thousand", "US", "USD", "RMB"]:
        text = text.replace(token, "")
    for sep in ["=", "≈"]:
        if sep in text:
            text = text.split(sep)[-1].strip()
    for token in ["`", "%", "$", "°"]:
        text = text.replace(token, "")
    low = text.lower()
    if low in {"true", "yes"}:
        text = "True"
    elif low in {"false", "no"}:
        text = "False"
    if "approximately" in text:
        text = text.replace("approximately", "").strip()
    if " or " in text:
        text = text.split(" or ")[0]
    m = re.match(r"[-+]?(?:[\d,]*\.*\d+) [^0-9 ]+$", text)
    if m:
        text = re.search(r"([-+]?(?:[\d,]*\.*\d+)) [^0-9 ]+$", text).group(1)  # type: ignore[union-attr]
    m = re.match(r"[^0-9 ]+ [-+]?(?:[\d,]*\.*\d+)$", text)
    if m:
        text = re.search(r"[^0-9 ]+ ([-+]?(?:[\d,]*\.*\d+))$", text).group(1)  # type: ignore[union-attr]
    if not text:
        text = "0"
    text = text.replace(",", "")
    try:
        return ast.literal_eval(text)
    except Exception:
        try:
            return float(text)
        except Exception:
            return 0


def _accuracy(prediction: Any, gt: Any) -> int:
    pred = _normalize(prediction)
    if isinstance(gt, bool):
        return int(pred is gt)
    if isinstance(gt, (int, float)) and not isinstance(gt, bool):
        return int(_compare_two_numbers(pred, gt))
    return int(str(pred).strip() == str(gt).strip())


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    answer = final_kwargs.get("answer") if isinstance(final_kwargs, dict) else None
    if answer is None:
        return {
            "correct": False,
            "score": 0.0,
            "metrics": {"acc": 0, "stage": "scored"},
            "detail": "FINAL payload missing answer",
        }
    expected = instance_result.get("answer")
    acc = _accuracy(answer, expected)
    return {
        "correct": bool(acc),
        "score": float(acc),
        "metrics": {"acc": acc, "stage": "scored"},
        "detail": f"pred={answer!r}, expected={expected!r}",
    }
