"""Evaluator for SciTab scientific-table claim verification.

Scorer source: a re-implementation from arXiv:2602.17937 (section 4.3, Table 4). The SciTab
repository (XinyuanLu00/SciTab) ships data and documentation but no scoring code; the SOTA agent's
repository scores with DSPy ``answer_exact_match`` during optimization and evaluation, while its
paper reports SciTab accuracy and 3-class macro-F1.

``evaluate`` sees one prediction at a time, while macro-F1 is a corpus-level statistic. It
therefore returns strict label extraction diagnostics plus the gold and predicted canonical
labels; call ``aggregate`` over the verdicts of a run to obtain accuracy (the headline) and the
3-class macro-F1 over supports / refutes / not enough info.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


# The SOTA agent's published 70.6 is the Accuracy column. Its released code
# (xiaodu0123/tabfact-prompt-optimization scripts/eval.py) scores with DSPy
# `answer_exact_match` and prints "<split> accuracy" -- there is no F1 in it, and
# SciTab's own repository ships no scorer at all. Accuracy is therefore the only
# quantity with an implementation behind it; it is the headline that aggregate()
# returns and that run_policy.json declares, with macro-F1 reported alongside.
OFFICIAL_METRIC = "accuracy_3class"
SCORER_SOURCE = (
    "accuracy per xiaodu0123/tabfact-prompt-optimization scripts/eval.py "
    "(DSPy answer_exact_match); macro-F1 reported alongside, reimplemented from "
    "arXiv:2602.17937 Table 4, which publishes both columns (70.6 Acc / 70.5 F1)"
)

LABELS: tuple[str, str, str] = ("supports", "refutes", "not enough info")
LABEL_TO_CODE: dict[str, str] = {
    "supports": "A",
    "refutes": "B",
    "not enough info": "C",
}
CODE_TO_LABEL: dict[str, str] = {value: key for key, value in LABEL_TO_CODE.items()}

_LABEL_ALIASES: dict[str, str] = {
    "support": "supports",
    "supports": "supports",
    "supported": "supports",
    "refute": "refutes",
    "refutes": "refutes",
    "refuted": "refutes",
    "not enough info": "not enough info",
    "not enough information": "not enough info",
    "nei": "not enough info",
}

_CODE_RE = re.compile(r"(?:^|\b)(?:option\s*|label\s*)?([ABC])(?:\b|$)", re.IGNORECASE)
_ALIAS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", re.IGNORECASE))
    for alias, label in sorted(_LABEL_ALIASES.items(), key=lambda item: (-len(item[0]), item[0]))
)


# ---------------------------------------------------------------------------
# Verdict and label normalization helpers
# ---------------------------------------------------------------------------


def _verdict(correct: bool, score: float, metrics: dict[str, Any], detail: str) -> dict[str, Any]:
    return {"correct": bool(correct), "score": float(score), "metrics": metrics, "detail": detail}


def _canonical_label(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().strip("`'\" .,:;()[]{}")
    if not text:
        return None

    upper = text.upper()
    if upper in CODE_TO_LABEL:
        return CODE_TO_LABEL[upper]

    lower = re.sub(r"\s+", " ", text.lower())
    if lower in LABEL_TO_CODE:
        return lower
    if lower in _LABEL_ALIASES:
        return _LABEL_ALIASES[lower]

    code_matches = {match.group(1).upper() for match in _CODE_RE.finditer(text)}
    label_matches = {
        label
        for label, pattern in _ALIAS_PATTERNS
        if pattern.search(text)
    }
    matches = {CODE_TO_LABEL[code] for code in code_matches} | label_matches
    if len(matches) == 1:
        return next(iter(matches))
    return None


def _expected_label(instance_result: Mapping[str, Any]) -> str | None:
    label = _canonical_label(instance_result.get("label"))
    if label is not None:
        return label
    return _canonical_label(instance_result.get("answer"))


def _flatten_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, Mapping):
        out: list[str] = []
        for item in value.values():
            out.extend(_flatten_values(item))
        return out
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_flatten_values(item))
        return out
    return [str(value)]


def _extract_prediction(final_kwargs: Mapping[str, Any]) -> tuple[str | None, str]:
    preferred_keys = ("answer", "label", "prediction", "final_answer", "classification")
    for key in preferred_keys:
        if key not in final_kwargs:
            continue
        values = _flatten_values(final_kwargs.get(key))
        raw = "\n".join(item for item in values if str(item).strip()).strip()
        label = _canonical_label(raw)
        if label is not None or raw:
            return label, raw

    values = _flatten_values(final_kwargs)
    raw = "\n".join(item for item in values if str(item).strip()).strip()
    return _canonical_label(raw), raw


# ---------------------------------------------------------------------------
# Official paper aggregate: 3-class macro-F1 plus accuracy
# ---------------------------------------------------------------------------


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def wilson_interval(correct: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% CI for Accuracy. Valid because Accuracy IS a proportion of instances."""

    if n <= 0:
        return None
    p = correct / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def bootstrap_macro_f1(
    golds: list[str | None],
    preds: list[str | None],
    labels: Iterable[str] = LABELS,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[float] | None:
    """95% CI for macro-F1 by resampling INSTANCES, paired (gold, pred) together.

    A Wilson interval cannot be placed on macro-F1: it is an average of three
    ratios of ratios, not a count over trials, so the binomial derivation does not
    hold and the interval it produces has no stated coverage. Resampling the
    instances and recomputing the whole statistic makes no distributional
    assumption. Seeded, so a reported interval is reproducible.
    """

    import random

    pairs = [(g, p) for g, p in zip(golds, preds) if g in tuple(labels)]
    if len(pairs) < 2:
        return None
    rng = random.Random(seed)
    n = len(pairs)
    draws = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        draws.append(score_labels([g for g, _ in sample], [p for _, p in sample],
                                  labels=labels)["macro_f1"])
    draws.sort()
    lo = draws[int(0.025 * (n_boot - 1))]
    hi = draws[int(0.975 * (n_boot - 1))]
    return [round(lo, 6), round(hi, 6)]


def score_labels(
    expected_labels: Iterable[str | None],
    predicted_labels: Iterable[str | None],
    *,
    labels: Iterable[str] = LABELS,
) -> dict[str, Any]:
    """Compute the paper's 3-class macro-F1 and accuracy from label pairs."""

    golds = list(expected_labels)
    preds = list(predicted_labels)
    if len(golds) != len(preds):
        raise ValueError(f"expected/predicted length mismatch: {len(golds)} != {len(preds)}")

    label_list = list(labels)
    per_label: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for label in label_list:
        tp = sum(1 for gold, pred in zip(golds, preds) if gold == label and pred == label)
        fp = sum(1 for gold, pred in zip(golds, preds) if gold != label and pred == label)
        fn = sum(1 for gold, pred in zip(golds, preds) if gold == label and pred != label)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        f1_values.append(f1)
        per_label[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": sum(1 for gold in golds if gold == label),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    valid_gold = [gold for gold in golds if gold in label_list]
    correct = sum(1 for gold, pred in zip(golds, preds) if gold in label_list and gold == pred)
    n = len(valid_gold)
    return {
        "macro_f1": sum(f1_values) / len(label_list) if label_list else 0.0,
        "accuracy": _safe_div(correct, n),
        "n": n,
        "n_total": len(golds),
        "labels": label_list,
        "per_label": per_label,
    }


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-instance verdicts into the official SciTab paper metric."""

    rows = list(verdicts)
    expected: list[str | None] = []
    predicted: list[str | None] = []
    for row in rows:
        metrics = row.get("metrics", {}) if isinstance(row, Mapping) else {}
        if not isinstance(metrics, Mapping):
            metrics = {}
        expected.append(_canonical_label(metrics.get("expected_label") or metrics.get("expected")))
        predicted.append(_canonical_label(metrics.get("predicted_label") or metrics.get("predicted")))

    stats = score_labels(expected, predicted, labels=LABELS)
    n = int(stats["n"])
    correct = round(float(stats["accuracy"]) * n)
    metrics = {
        "official_metric": OFFICIAL_METRIC,
        "scorer_source": SCORER_SOURCE,
        # Each interval by the derivation that actually holds for its statistic.
        "accuracy_ci95": wilson_interval(correct, n),
        "accuracy_ci95_method": "Wilson score interval (Accuracy is a proportion)",
        "macro_f1_ci95": bootstrap_macro_f1(expected, predicted),
        "macro_f1_ci95_method": "paired bootstrap over instances, 2000 draws, seed 0",
        # Both columns of the SOTA agent's Table 4, so neither number can be picked
        # after the fact.
        "comparator_accuracy": 70.6,
        "comparator_macro_f1": 70.5,
        # A constant "supports" solver on the published label distribution
        # (457/411/356). Neither column starts at zero, and they do not start at the
        # same place: 19 points apart on identical predictions.
        "null_floor_accuracy": 0.3734,
        "null_floor_macro_f1": 0.1812,
        **stats,
    }
    return _verdict(
        False,
        float(stats["accuracy"]),
        metrics,
        f"accuracy={stats['accuracy']:.6f} (headline, vs 70.6), "
        f"3-class macro-F1={stats['macro_f1']:.6f} (alongside, vs 70.5), n={stats['n']}",
    )


# ---------------------------------------------------------------------------
# Per-instance hook
# ---------------------------------------------------------------------------


def evaluate(
    workspace_dir: str | Path,
    final_kwargs: dict[str, Any],
    instance_result: dict[str, Any],
    *,
    instance_index: int,
) -> dict[str, Any]:
    """Extract one strict veracity label and emit fields needed for macro-F1."""

    del workspace_dir
    expected = _expected_label(instance_result or {})
    if expected is None:
        return _verdict(
            False,
            0.0,
            {
                "stage": "invalid_gold",
                "instance_index": int(instance_index),
                "official_metric": OFFICIAL_METRIC,
                "scorer_source": SCORER_SOURCE,
                "f1_labels": list(LABELS),
            },
            "paper-reimpl fallback: missing or invalid gold label",
        )

    predicted, raw = _extract_prediction(final_kwargs or {})
    correct = predicted == expected
    metrics = {
        "official_metric": OFFICIAL_METRIC,
        "scorer_source": SCORER_SOURCE,
        "aggregation_required": True,
        "f1_labels": list(LABELS),
        "instance_index": int(instance_index),
        "expected": LABEL_TO_CODE[expected],
        "expected_label": expected,
        "predicted": LABEL_TO_CODE.get(predicted) if predicted else None,
        "predicted_label": predicted,
        "raw_prediction": raw,
        "accuracy_contribution": 1.0 if correct else 0.0,
    }
    if predicted is None:
        return _verdict(
            False,
            0.0,
            metrics,
            "paper-reimpl fallback: could not extract exactly one SciTab label; "
            "counts as wrong in aggregate macro-F1",
        )

    detail = (
        "paper-reimpl fallback: label matches gold; aggregate with 3-class macro-F1"
        if correct
        else f"paper-reimpl fallback: predicted {predicted}, expected {expected}; "
             "aggregate with 3-class macro-F1"
    )
    return _verdict(correct, 1.0 if correct else 0.0, metrics, detail)


__all__ = ["LABELS", "aggregate", "evaluate", "score_labels"]
