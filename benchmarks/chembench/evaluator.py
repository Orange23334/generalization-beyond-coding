"""Score one ChemBench answer with ChemBench's own metric.

Headline metric: `overall_score = total_correct / total_questions`, the micro average over all
2,785 questions, as computed by submit.py of the benchmark's leaderboard Space. Per question the
quantity is upstream's `all_correct`, from metrics.py of chembench 0.3.0, shipped unchanged as
`_official_chembench_metrics.py`:

  * multiple choice: set(found) == set(every option whose target_score is 1). Set equality, so
    a partially right selection is wrong, and a multi-answer question needs all of them.
  * numeric: mae(found, expected) == 0. Exact equality, with no tolerance.

A refusal is a zero, not a gap. Upstream's evaluate.py notes that a refusal returns metrics = {}
and `.get("all_correct", 0)` turns it into a zero, which is then divided by the full question
count. An unanswered question therefore costs as much as a wrong one, and this evaluator
reproduces that and does not drop the row.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).parent))

import _official_chembench_metrics as official          # noqa: E402
from dataset_adapter import SCORER_SOURCE, SOURCE_URL   # noqa: E402

OFFICIAL_METRIC = "overall_score"
ANSWER_KEYS = ("answer", "final_answer", "prediction", "answers")

# chemical_preference asks which of two molecules a medicinal chemist would rather pursue. The
# benchmark's own authors report that models there are "often indistinguishable from random
# guessing, even though these same models excel in other tasks in ChemBench", so the 1,000
# questions it contributes measure agreement with expert taste rather than chemistry. The
# headline stays the official 2,785-question micro average; aggregate() reports the other 1,785
# alongside it so both are visible.
PREFERENCE_TOPIC = "chemical_preference"


def _as_letters(raw: Any) -> list[str]:
    """The answer letters, in the surface ChemBench itself asks for.

    Upstream's prompt is explicit: "Please answer by responding with the letter(s) of the correct
    answer(s). Separate multiple answers with a comma", and its extractor expects "one or multiple
    comma-separated single letters of the alphabet, never full words". The dict `all_correct`
    compares against is keyed by those letters (utils.py::get_answer_list). Scoring option TEXT
    instead would be wrong twice over: it is not the published surface, and option strings
    legitimately contain commas ("Venous dilatation, especially in the lower legs"), which splits
    one option into two and fails 350 of 2,542 multiple-choice questions on the gold itself.
    """
    if isinstance(raw, (list, tuple, set)):
        cand = [str(x) for x in raw]
    else:
        cand = re.split(r"[,;\s]+", str(raw))
    out, seen = [], set()
    for c in cand:
        c = c.strip().strip(".)").upper()
        if len(c) == 1 and c.isalpha() and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}

    raw, used_key = None, None
    for k in ANSWER_KEYS:
        if fk.get(k) is not None:
            raw, used_key = fk[k], k
            break

    expected = ir.get("expected")
    kind = str(ir.get("kind") or "")
    correct, err = False, None

    if raw is not None and str(raw).strip():
        try:
            found: Any = _as_letters(raw) if kind == "multiple_choice" else str(raw).strip()
            correct = bool(official.all_correct(found, expected))
        except Exception as e:
            # Upstream turns an unusable answer into a zero via .get("all_correct", 0); the
            # exception is recorded so a systematically unparseable answer is distinguishable
            # from an answer that was simply wrong.
            err = f"{type(e).__name__}: {e}"

    return {
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "metrics": {
            "pattern": "chembench-official-all-correct",
            "scorer_source": SCORER_SOURCE,
            "source_url": SOURCE_URL,
            "headline_metric": OFFICIAL_METRIC,
            "uuid": ir.get("uuid"),
            "question_name": ir.get("name"),
            "topic": ir.get("topic"),
            "subfield": ir.get("subfield"),
            "kind": kind,
            "preferred_score": ir.get("preferred_score"),
            "ground_truth": str(expected)[:300],
            "raw_prediction": str(raw)[:300] if raw is not None else None,
            "answer_key_used": used_key,
            "answer_missing": raw is None,
            "scorer_error": err,
            "instance_index": instance_index,
        },
        "detail": (f"chembench[{ir.get('topic')}/{kind}] all_correct={correct}"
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

    by_topic: dict[str, list] = defaultdict(list)
    by_kind: dict[str, list] = defaultdict(list)
    for r in rows:
        by_topic[str(r["metrics"].get("topic"))].append(r)
        by_kind[str(r["metrics"].get("kind"))].append(r)

    non_pref = [r for r in rows if r["metrics"].get("topic") != PREFERENCE_TOPIC]
    errs = [r for r in rows if r["metrics"].get("scorer_error")]

    out: dict[str, Any] = {
        "headline_metric": OFFICIAL_METRIC,
        "scorer_source": SCORER_SOURCE,
        "n": len(rows),
        "overall_score": _pct([r.get("score") for r in rows]),
        "n_scorer_errors": len(errs),
        "topic_scores": {t: {"n": len(g), "score": _pct([r.get("score") for r in g])}
                         for t, g in sorted(by_topic.items())},
        "by_kind": {k: {"n": len(g), "score": _pct([r.get("score") for r in g])}
                    for k, g in sorted(by_kind.items())},
        "overall_score_excluding_chemical_preference": _pct([r.get("score") for r in non_pref]),
        "n_excluding_chemical_preference": len(non_pref),
    }
    if errs:
        out["scorer_errors"] = sorted({str(r["metrics"]["scorer_error"])[:120] for r in errs})
    out["comparability_note"] = (
        "overall_score is the official 2,785-question micro average and is what the leaderboard "
        "and every published number use. overall_score_excluding_chemical_preference covers the "
        "1,785 questions that are not the expert-preference block, which the benchmark's own "
        "authors report models answer near chance."
    )
    return out
