# Origin: MoCA-Agent (UBC-NLP), https://github.com/UBC-NLP/MoCA-Agent,
# commit f8004486749f7061e4f426320f71283e66a649a2, file mocafin/executor.py.
# License: MIT, Copyright (c) 2026 The MoCA-Fin Authors (see THIRD_PARTY_NOTICES.md).
# Not modified: the code below this header is the upstream file.
"""Safe code execution and answer comparison helpers for MoCA-Fin."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time

from .config import EXECUTION_TIMEOUT


_SAFETY_HEADER = textwrap.dedent(
    """\
    import builtins

    _ALLOWED_IMPORTS = {"math", "statistics", "decimal", "fractions", "re", "string"}
    _REAL_IMPORT = builtins.__import__

    def _safe_import(name, *args, **kwargs):
        base = name.split(".")[0]
        if base not in _ALLOWED_IMPORTS:
            raise ImportError(f"Import of '{name}' is not allowed in the sandbox.")
        return _REAL_IMPORT(name, *args, **kwargs)

    builtins.__import__ = _safe_import
    """
)


def execute_code(code: str, timeout: int = EXECUTION_TIMEOUT) -> dict:
    safe_code = _SAFETY_HEADER + "\n" + code

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        delete=False,
        encoding="utf-8",
    ) as handle:
        handle.write(safe_code)
        tmp_path = handle.name

    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - start
        return {
            "success": proc.returncode == 0,
            "output": proc.stdout.strip(),
            "error": proc.stderr.strip(),
            "execution_time": elapsed,
        }
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - start
        return {
            "success": False,
            "output": "",
            "error": f"Code execution timed out after {timeout}s.",
            "execution_time": elapsed,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - start
        return {
            "success": False,
            "output": "",
            "error": str(exc),
            "execution_time": elapsed,
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _clean_value(value: str) -> str:
    text = value.strip()
    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    return re.sub(r"[,%$€£¥\s]", "", text)


_PCT_TRIGGERS = re.compile(
    r"\b(as a percentage|expressed as a percentage|as a %|as %|in percent|in %)\b",
    re.IGNORECASE,
)


def normalize_percent_output(predicted: str, question: str) -> str:
    """If the question asks for a value 'as a percentage' but the agent output
    is a decimal fraction (|x| <= 1), rescale by 100. Idempotent for non-triggers."""
    if not predicted or not question:
        return predicted
    if not _PCT_TRIGGERS.search(question):
        return predicted
    try:
        value = float(_clean_value(str(predicted)))
    except (TypeError, ValueError):
        return predicted
    if abs(value) > 1.0:
        return predicted
    return f"{value * 100:.6f}"


def answers_match(
    predicted: str,
    gold: str,
    tolerance: float = 0.01,
    *,
    source: str = "",
    answer_type: str = "",
    scale: str = "",
    gold_answers: list[str] | None = None,
    eval_protocol: str = "default",
) -> bool:
    if eval_protocol == "financereasoning":
        return _financereasoning_match(predicted, gold)

    if source.lower() == "tatqa":
        return _tatqa_answers_match(
            predicted=predicted,
            gold=gold,
            answer_type=answer_type,
            scale=scale,
            gold_answers=gold_answers,
            tolerance=tolerance,
        )

    pred = _clean_value(predicted)
    gold_clean = _clean_value(gold)

    try:
        pred_num = float(pred)
        gold_num = float(gold_clean)

        def rel_match(a: float, b: float) -> bool:
            if b == 0:
                return abs(a) < 1e-6
            return abs(a - b) / abs(b) <= tolerance

        if rel_match(pred_num, gold_num):
            return True
        if rel_match(pred_num * 100, gold_num):
            return True
        if rel_match(pred_num / 100, gold_num):
            return True
        return False
    except ValueError:
        pred_lower = pred.lower()
        gold_lower = gold_clean.lower()
        if pred_lower in {"true", "false"} and gold_lower in {"yes", "no"}:
            return (pred_lower == "true" and gold_lower == "yes") or (
                pred_lower == "false" and gold_lower == "no"
            )
        if pred_lower in {"yes", "no"} and gold_lower in {"true", "false"}:
            return (pred_lower == "yes" and gold_lower == "true") or (
                pred_lower == "no" and gold_lower == "false"
            )
        return pred_lower == gold_lower


def _financereasoning_match(predicted: str, gold: str) -> bool:
    """Replicates BUPT-Reasoning-Lab/FinanceReasoning `within_eps`:
    eps = 0.002 * |gt|; pred is accepted if gt-eps <= pred <= gt+eps."""
    try:
        pred_num = float(_clean_value(str(predicted)))
        gold_num = float(_clean_value(str(gold)))
    except (TypeError, ValueError):
        return False
    eps = abs(gold_num) * 0.002
    return gold_num - eps <= pred_num <= gold_num + eps


def _tatqa_answers_match(
    predicted: str,
    gold: str,
    answer_type: str,
    scale: str,
    gold_answers: list[str] | None,
    tolerance: float,
) -> bool:
    answer_type = (answer_type or "").lower()
    scale = (scale or "").lower()
    gold_items = [str(item) for item in (gold_answers or [gold]) if str(item).strip()]

    if answer_type == "multi-span":
        pred_items = _parse_span_items(predicted)
        if not pred_items:
            return False
        return _normalized_multiset(pred_items) == _normalized_multiset(gold_items)

    if answer_type == "span":
        if _text_matches(predicted, gold):
            return True
        if len(gold_items) == 1 and _numeric_text_match(predicted, gold_items[0], scale=scale, tolerance=tolerance):
            return True
        return False

    if answer_type in {"arithmetic", "count"}:
        return _numeric_match(predicted, gold, tolerance=tolerance, scale=scale, answer_type=answer_type)

    if gold_items and len(gold_items) > 1:
        pred_items = _parse_span_items(predicted)
        return _normalized_multiset(pred_items) == _normalized_multiset(gold_items)
    return _text_matches(predicted, gold)


def _parse_span_items(value: str) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except Exception:
        pass

    if "\n" in text:
        items = [item.strip() for item in text.splitlines() if item.strip()]
        if len(items) > 1:
            return items

    if ", " in text:
        return [item.strip() for item in text.split(", ") if item.strip()]

    return [text]


def _normalized_multiset(items: list[str]) -> list[str]:
    return sorted(_normalize_text(item) for item in items if _normalize_text(item))


def _normalize_text(value: str) -> str:
    text = str(value or "").lower().strip()
    text = text.replace("\n", " ")
    text = re.sub(r"[\[\]\{\}\(\)\"']", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9%./&\\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _text_matches(predicted: str, gold: str) -> bool:
    return _normalize_text(predicted) == _normalize_text(gold)


def _numeric_text_match(predicted: str, gold_text: str, *, scale: str, tolerance: float) -> bool:
    gold_candidates = _extract_numbers(gold_text)
    pred_candidates = _extract_numbers(predicted)
    if len(gold_candidates) != 1 or len(pred_candidates) != 1:
        return False
    inferred_scale = scale or _infer_scale_from_text(gold_text)
    return _numeric_match_values(pred_candidates[0], gold_candidates[0], tolerance=tolerance, scale=inferred_scale)


def _numeric_match(predicted: str, gold: str, *, tolerance: float, scale: str, answer_type: str) -> bool:
    pred_candidates = _extract_numbers(predicted)
    gold_candidates = _extract_numbers(gold)
    if len(pred_candidates) != 1 or len(gold_candidates) != 1:
        return False

    pred_num = pred_candidates[0]
    gold_num = gold_candidates[0]

    if answer_type == "count":
        return int(round(pred_num)) == int(round(gold_num))

    return _numeric_match_values(pred_num, gold_num, tolerance=tolerance, scale=scale)


def _numeric_match_values(pred_num: float, gold_num: float, *, tolerance: float, scale: str) -> bool:
    def rel_match(a: float, b: float) -> bool:
        if b == 0:
            return abs(a) < 1e-6
        return abs(a - b) / abs(b) <= tolerance

    multipliers = [1.0]
    scale = (scale or "").lower()
    if scale == "percent":
        multipliers.extend([100.0, 0.01])
    elif scale == "thousand":
        multipliers.extend([1000.0, 0.001])
    elif scale == "million":
        multipliers.extend([1_000_000.0, 1e-6])
    elif scale == "billion":
        multipliers.extend([1_000_000_000.0, 1e-9])
    else:
        multipliers.extend([100.0, 0.01])

    checked: set[float] = set()
    for multiplier in multipliers:
        if multiplier in checked:
            continue
        checked.add(multiplier)
        if rel_match(pred_num * multiplier, gold_num):
            return True
    return False


def _extract_numbers(value: str) -> list[float]:
    matches = re.findall(r"[-+]?\d[\d,]*\.?\d*", str(value or ""))
    numbers: list[float] = []
    for match in matches:
        try:
            numbers.append(float(match.replace(",", "")))
        except Exception:
            continue
    return numbers


def _infer_scale_from_text(value: str) -> str:
    text = str(value or "").lower()
    if "%" in text or "percent" in text:
        return "percent"
    for scale in ("billion", "million", "thousand"):
        if scale in text:
            return scale
    return ""
