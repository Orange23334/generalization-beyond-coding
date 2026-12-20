"""Score one GISA answer with GISA's own scorer.

Per-instance score. The paper scores each question with the official metric of its answer type,
because the SOTA agent (SearchOS) reports its results per answer type: `item_em` for item answers,
`set_f1` for sets, `list_content_f1` for lists and `table_item_f1` for tables (`PER_TYPE_METRIC`).
That value is what `score` carries, for every agent, and `aggregate()` reports its mean as
`per_type_score`.

`global_em` -- the per-query exact match the benchmark reports as "Overall EM", the column on
which the defining paper's best system scores 19.30 -- is recorded on every row and averaged in
`aggregate()` as `overall_em`. The format-specific quantities (item EM, set F1, list content F1 +
order score, table row F1 and item F1) are recorded per row and averaged within their format.

The scorer is `run_evaluation.py::SimpleEvaluator.evaluate_one`, vendored without changes to its
code. It takes the gold as a file path, so the gold text travels in `instance_result` and is
written to a temporary file at scoring time; nothing about the gold reaches the task container.

Answer surface. GISA's own extractor reads a TSV out of a ```tsv fenced block and falls back to
treating the whole string as TSV. That fallback is why the task asks for a bare TSV and why the
evaluator hands the raw string through untouched: reformatting the agent's answer before scoring
would score a different parser instead of GISA's.
"""
from __future__ import annotations

import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).parent))

import _official_gisa_eval as official          # noqa: E402
from dataset_adapter import SCORER_SOURCE, SOURCE_URL   # noqa: E402

OFFICIAL_METRIC = "global_em"
# The official metric of each answer type: what the per-instance score is.
PER_TYPE_METRIC = {"item": "item_em", "set": "set_f1", "list": "list_content_f1", "table": "table_item_f1"}
ANSWER_KEYS = ("answer", "final_answer", "prediction", "table", "tsv")

FORMAT_METRICS = {
    "item":  ("item_em",),
    "set":   ("set_f1", "set_precision", "set_recall"),
    "list":  ("list_content_f1", "list_order_score"),
    "table": ("table_row_f1", "table_item_f1",
              "table_row_precision", "table_row_recall",
              "table_item_precision", "table_item_recall"),
}


def _score_one(prediction: str, gold_csv: str, answer_type: str, qid: Any) -> dict[str, Any]:
    ev = official.SimpleEvaluator()
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(gold_csv)
        gt_path = fh.name
    try:
        return ev.evaluate_one(prediction, gt_path, answer_type, qid=qid)
    finally:
        Path(gt_path).unlink(missing_ok=True)


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}

    raw, used_key = None, None
    for k in ANSWER_KEYS:
        if fk.get(k) is not None:
            raw, used_key = fk[k], k
            break

    answer_type = str(ir.get("answer_type") or "table").lower()
    gold_csv = ir.get("gold_csv") or ""
    qid = ir.get("gisa_id")

    if raw is None or not str(raw).strip():
        # No answer is not a parse failure to be forgiven -- it is a zero, on every format.
        metrics = {"global_em": 0, "question_type": answer_type}
        for m in FORMAT_METRICS.get(answer_type, ()):
            metrics[m] = 0.0
    else:
        metrics = _score_one(str(raw), gold_csv, answer_type, qid)

    em = int(metrics.get("global_em") or 0)
    per_type_metric = PER_TYPE_METRIC.get(answer_type, OFFICIAL_METRIC)
    per_type_score = float(metrics.get(per_type_metric) or 0)

    out = {
        "pattern": "gisa-official-global-em",
        "scorer_source": SCORER_SOURCE,
        "source_url": SOURCE_URL,
        "headline_metric": OFFICIAL_METRIC,
        "per_type_metric": per_type_metric,
        "per_type_score": per_type_score,
        "gisa_id": qid,
        "answer_type": answer_type,
        "question_type": ir.get("question_type"),
        "topic": ir.get("topic"),
        "answer_key_used": used_key,
        "answer_missing": raw is None,
        "raw_prediction": str(raw)[:400] if raw is not None else None,
        "instance_index": instance_index,
    }
    for k, v in metrics.items():
        if k != "question_type":
            out[k] = v

    return {
        "correct": bool(em),
        "score": per_type_score,
        "metrics": out,
        "detail": (f"gisa[{answer_type}] id={qid} {per_type_metric}={per_type_score} global_em={em} "
                   + " ".join(f"{m}={metrics.get(m)}" for m in FORMAT_METRICS.get(answer_type, ()))),
    }


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r["metrics"] for r in verdicts
            if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    if not rows:
        return {"headline_metric": OFFICIAL_METRIC, "n": 0}

    by_format: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_subset: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_format[str(r.get("answer_type"))].append(r)
        by_subset[str(r.get("question_type"))].append(r)

    out: dict[str, Any] = {
        "headline_metric": "per_type_score",
        "scorer_source": SCORER_SOURCE,
        "n": len(rows),
        "per_type_score": _mean([r.get("per_type_score") for r in rows]),
        "overall_em": _mean([r.get("global_em") for r in rows]),
        "by_answer_type": {},
        "by_subset": {},
    }
    for fmt, group in sorted(by_format.items()):
        entry = {"n": len(group), "overall_em": _mean([g.get("global_em") for g in group])}
        for m in FORMAT_METRICS.get(fmt, ()):
            entry[m] = _mean([g.get(m) for g in group])
        out["by_answer_type"][fmt] = entry
    for sub, group in sorted(by_subset.items()):
        out["by_subset"][sub] = {"n": len(group),
                                 "overall_em": _mean([g.get("global_em") for g in group])}
    # The live subset is refreshed upstream on the maintainers' schedule. A run that mixes the
    # two subsets is still one number, but only the stable half is comparable across time.
    out["comparability_note"] = (
        "overall_em spans both subsets; by_subset['stable'] is the half that stays comparable "
        "across upstream refreshes of the live queries."
    )
    return out
