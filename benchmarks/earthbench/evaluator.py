"""Grader for Earth-Bench. The benchmark's own end-to-end scorer, copied and called.

What is copied
--------------
``_official_end_to_end.py`` is ``evaluate/end_to_end_single.py`` from
github.com/opendatalab/Earth-Agent @ ca1dfaef750654331308a434966d307f1728fd90 (MIT). The copy here
is the upstream file with an origin header of comment lines above it; the sha256 named below
(6c3764bdfe44e51f34507aa32fc64f53da66578c1b1b220ffd3ba2cf14cabaa2) is that of the upstream file.
Its ``extract_answer_from_text`` and ``calculate_accuracy`` are called here, per instance and
again over the whole set in ``aggregate()``. Nothing about the metric is reimplemented.

Why the ``_single`` variant and not ``end_to_end.py``
-----------------------------------------------------
The two files are identical except for one line. ``end_to_end.py`` L69/L154 iterate
``list(gt_dict.items())[188:]`` -- the last 59 rows, question190-question248 -- which is the RGB
slice and not the paper's Table 1. ``end_to_end_single.py`` is the same code with ``[:]``.
On the repository's own released predictions the ``[:]`` file returns gpt5_AP 162/247 = 65.59%,
gpt5_IF 156/247 = 63.16%, Kimik2_IF 140/247 = 56.68%, and the positional modality slices give
61.00 / 75.00 / 59.32, the values of arXiv v1/v2 Table 1 and of v3's Appendix Tables 8/9/10.

The denominator is pinned at 247, which the official code does not do
----------------------------------------------------------------------
``calculate_accuracy`` computes ``correct_answers / evaluated_questions`` and a question with no
prediction is skipped before ``evaluated_questions`` is incremented, so the published denominator
floats with each system's own failure rate. Earth-Agent (GPT-5) answered all 247, so its 65.59%
is 162/247 either way. The headline of ``aggregate()`` is pinned at 247 so that a run with
missing answers is not rewarded; the official floating-denominator number is reported beside it as
``accuracy_official_floating_denominator``. For a run over a sample of the instances, read that
field (or average the per-instance scores), not the pinned headline.

The GPT-4o step of the official pipeline is not run for the coding agent
------------------------------------------------------------------------
Upstream of the scorer, ``process/polish_answer.py`` makes a per-question GPT-4o call that rewrites
free text into ``<Answer>X<Answer>``. The agent phase here reaches only the model endpoint, so the
task instruction requires the agent to emit ``<Answer>X<Answer>`` itself, and branch 2 of the
official extractor fires directly.

The second key is reported, never substituted
----------------------------------------------
``benchmark/question.json``'s whitelist disagrees with the scorer's key on 29 of 247. Scoring the
released gpt5_AP predictions against the whitelist instead moves 65.59 -> 67.61 overall and
59.32 -> 69.49 on RGB. ``aggregate()`` reports both; only the scorer's key is comparable to 65.59.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

SCORER_SOURCE = (
    "opendatalab/Earth-Agent @ca1dfaef750654331308a434966d307f1728fd90 "
    "evaluate/end_to_end_single.py::calculate_accuracy (+extract_answer_from_text), vendored "
    "byte-verbatim as _official_end_to_end.py, sha256 "
    "6c3764bdfe44e51f34507aa32fc64f53da66578c1b1b220ffd3ba2cf14cabaa2"
)
OFFICIAL_METRIC = "end_to_end_final_answer_accuracy"
EVAL_N = 247                 # the full scorable set, and the pinned denominator
MODALITIES = ("Spectrum", "Products", "RGB")

_OFFICIAL = None


def _official():
    """Load the vendored upstream scorer by path.

    Loaded by path rather than imported so the upstream code stays untouched (a package-style
    import would want a name change). The emitter resolves it as a dependency because
    "_official_end_to_end.py" appears here as a string constant naming a file beside this one.
    """
    global _OFFICIAL
    if _OFFICIAL is None:
        path = Path(__file__).resolve().parent / "_official_end_to_end.py"
        if not path.is_file():
            raise RuntimeError(f"vendored official scorer missing at {path}")
        spec = importlib.util.spec_from_file_location("_earthbench_official", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _OFFICIAL = mod
    return _OFFICIAL


def _scored_text(final_kwargs: Mapping[str, Any]) -> tuple[str, str | None]:
    """The text the official extractor is run over, and which field it came from."""
    for key in ("answer", "final_answer", "choice", "prediction"):
        val = final_kwargs.get(key)
        if val is None:
            continue
        text = val if isinstance(val, str) else str(val)
        if text.strip():
            return text, key
    return "", None


def _branch(text: str) -> str:
    """Which of the official extractor's four branches decided this answer.

    A diagnostic, not a change to the score: the cascade's last branch is a bare
    ``\\b([A-F])\\b`` last-match fallback, which can award credit to text that is not an answer
    at all (an HTML error page, for example). Counting its uses makes that noise visible.
    """
    if not text:
        return "empty->FAIL"
    if "FAIL" in text:
        return "1:FAIL"
    if re.search(r"<Answer>([A-F])<Answer>", text, re.IGNORECASE):
        return "2:<Answer>X<Answer>"
    if re.search(r"<Answer>([A-F])</Answer>", text, re.IGNORECASE):
        return "3:<Answer>X</Answer>"
    if re.findall(r"\b([A-F])\b", text):
        return "4:last-standalone-letter"
    return "no-match->UNKNOWN"


def _score_one(official, question_index: str, gold: str, text: str) -> dict[str, Any]:
    """One call into the official scorer, over a one-row key and a one-row prediction."""
    res = official.calculate_accuracy(
        [{"question_index": question_index, "final_answer": gold, "tool_calls": []}],
        [{"question_id": question_index, "final_answer": text}],
    )
    row = (res.get("detailed_results") or [{}])[0]
    return {"correct": res.get("correct_answers", 0) == 1,
            "predicted": row.get("predicted"),
            "status": row.get("status")}


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    official = _official()
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}

    qindex = str(ir.get("question_index") or f"question_{instance_index}")
    gold = str(ir.get("ground_truth") or "")
    whitelist = str(ir.get("ground_truth_whitelist") or "")
    text, field = _scored_text(fk)

    primary = _score_one(official, qindex, gold, text)
    secondary = _score_one(official, qindex, whitelist, text) if whitelist else None

    return {
        "correct": bool(primary["correct"]),
        "score": 1.0 if primary["correct"] else 0.0,
        "metrics": {
            "official_metric": OFFICIAL_METRIC,
            "scorer_source": SCORER_SOURCE,
            "question_index": qindex,
            "question_number": ir.get("question_number"),
            "subset": ir.get("subset"),
            "subset_nominal": ir.get("subset_nominal"),
            "ground_truth": gold,
            "predicted": primary["predicted"],
            "status": primary["status"],
            "extraction_branch": _branch(text),
            "scored_field": field,
            "raw_prediction": text[:300],
            "ground_truth_whitelist": whitelist,
            "correct_vs_whitelist": None if secondary is None else bool(secondary["correct"]),
            "keys_disagree": bool(ir.get("keys_disagree")),
            # A gold that is not a letter cannot be produced by the official extractor, which only
            # ever returns A-F, FAIL or UNKNOWN. Three of the 247 are in that state, so the hard
            # ceiling under this scorer is 244/247 = 98.79%.
            "gold_is_letter": bool(ir.get("gold_is_letter")),
            "n_data_files": ir.get("n_data_files"),
            "data_bytes": ir.get("data_bytes"),
            "instance_index": instance_index,
        },
        "detail": (f"{qindex} [{ir.get('subset')}] extract({field})={primary['predicted']!r} "
                   f"vs gold {gold!r} -> {primary['status']}"),
    }


def _accuracy_over(official, rows, key: str) -> dict[str, Any]:
    """Call the official calculate_accuracy over a set of rows, using `key` as the gold field."""
    gt, pred = [], []
    for r in rows:
        m = r["metrics"]
        qi = str(m.get("question_index") or "")
        if not qi:
            continue
        gt.append({"question_index": qi, "final_answer": str(m.get(key) or ""), "tool_calls": []})
        pred.append({"question_id": qi, "final_answer": str(m.get("raw_prediction") or "")})
    if not gt:
        return {"correct_answers": 0, "evaluated_questions": 0, "accuracy": 0.0}
    return official.calculate_accuracy(gt, pred)


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    official = _official()
    rows = [r for r in verdicts
            if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]

    full = _accuracy_over(official, rows, "ground_truth")
    correct = int(full.get("correct_answers", 0))
    # The headline is the "Accuracy" column of arXiv:2509.23141 Table 1, computed by the code
    # above, over a denominator pinned at the 247 scorable questions.
    accuracy = 100.0 * correct / EVAL_N

    per_subset: dict[str, Any] = {}
    for name in MODALITIES:
        sub = [r for r in rows if r["metrics"].get("subset") == name]
        if not sub:
            per_subset[name] = None
            continue
        res = _accuracy_over(official, sub, "ground_truth")
        wl = _accuracy_over(official, sub, "ground_truth_whitelist")
        per_subset[name] = {
            "n": len(sub),
            "correct": int(res.get("correct_answers", 0)),
            "accuracy": round(100.0 * res.get("accuracy", 0.0), 4),
            "accuracy_vs_whitelist_key": round(100.0 * wl.get("accuracy", 0.0), 4),
        }

    wl_full = _accuracy_over(official, rows, "ground_truth_whitelist")
    branches: dict[str, int] = {}
    for r in rows:
        b = str(r["metrics"].get("extraction_branch"))
        branches[b] = branches.get(b, 0) + 1

    return {
        "correct": False,
        "score": round(accuracy, 4),
        "metrics": {
            "official_metric": OFFICIAL_METRIC,
            "scorer_source": SCORER_SOURCE,
            "accuracy": round(accuracy, 4),
            "denominator_pinned": EVAL_N,
            "correct_answers": correct,
            "n_rows_scored": len(rows),
            "complete": len(rows) == EVAL_N,
            # What the official code returns unmodified: correct / evaluated_questions, the
            # denominator that floats with the system's own failure rate. Reported, not the bar.
            "accuracy_official_floating_denominator": round(100.0 * full.get("accuracy", 0.0), 4),
            "evaluated_questions_official": int(full.get("evaluated_questions", 0)),
            "accuracy_by_subset": per_subset,
            # The repository's other gold key. Reported so the RGB block can be read under both;
            # never compared to 65.59.
            "accuracy_vs_whitelist_key": round(100.0 * wl_full.get("accuracy", 0.0), 4),
            "n_rows_where_keys_disagree": sum(1 for r in rows
                                              if r["metrics"].get("keys_disagree")),
            "n_gold_not_a_letter": sum(1 for r in rows
                                       if not r["metrics"].get("gold_is_letter")),
            "extraction_branches": branches,
            "n_unanswered": sum(1 for r in rows if not r["metrics"].get("scored_field")),
        },
        "detail": (f"Accuracy {accuracy:.2f}% ({correct}/{EVAL_N} pinned) over "
                   f"{len(rows)} scored rows; official floating-denominator "
                   f"{100.0 * full.get('accuracy', 0.0):.2f}% over "
                   f"{full.get('evaluated_questions', 0)}"),
    }
