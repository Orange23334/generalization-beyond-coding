"""Grader for STaRK-PRIME. It calls the benchmark's own scorer; it does not reimplement it.

WHAT SCORES THIS
----------------
`_stark_qa_evaluator.py` next to this file is a byte-for-byte copy of `stark_qa/evaluator.py`
from https://github.com/snap-stanford/stark @ b246b9490b1dc216892ce78303140014506932c1 (PyPI
stark-qa 1.1.0, MIT License). That class is what the official Hugging Face leaderboard imports
(`from stark_qa.evaluator import Evaluator`, snap-stanford/stark-leaderboard
@ a4853d13040afec21215dfa629a7683825c46041, app.py line 24/31), and it is what runs here. The
four metrics are the leaderboard's own list, verbatim from app.py line 207:

    eval_metrics = ["hit@1", "hit@5", "recall@20", "mrr"]

HEADLINE
--------
`aggregate()["score"]` is Hit@1 x100, the column in which training-free systems publish their
PRIME results (ARK 48.2, AF-Retriever 46.2). Hit@5, Recall@20 and MRR are reported beside it in
`metrics`. STaRK defines no single score across its three datasets.

RECALL@20 IS THE OFFICIAL ONE
-----------------------------
AF-Retriever ships its own metric function (kramerlab/AF-Retriever
@ d96fc0edbd9608f0d9eac6bb852652a77c28d5cf, logger.py lines 16-47). Its hit@1, hit@5 and MRR are
numerically equivalent to the official evaluator's, but its recall@20 is not: line 36 computes
`recall_20 = hit_20 / min(20, len(ground_truth_ids))` where `hit_20` is a 0/1 indicator, and the
variable `hits` that counts gold answers in the top 20 (line 27) is never read. Recall@20 here is
the official `retrieval_recall(..., top_k=20)`, so it is not comparable with the r@20 column that
AF-Retriever publishes.

SUBMISSION HANDLING FOLLOWS THE LEADERBOARD, EXCEPT FOR ITS DENOMINATOR
-----------------------------------------------------------------------
Kept from app.py::process_single_instance:
  * only the first 100 submitted ids are scored --
    `pred_dict = {pred_rank[i]: -i for i in range(min(100, len(pred_rank)))}` (line 166);
  * the same dict-comprehension semantics, so a repeated id keeps its last (worst) position.
Not kept: app.py returns None for a query it cannot score, and `compute_metrics` then averages
over the non-None results only, so a missing or malformed submission leaves the denominator.
Here a query that cannot be scored is a zero: every instance is graded and `aggregate()` divides
by the number of instances it was handed.

An id outside the candidate pool is dropped and the ids below it move up. That is what the
official evaluator does with a non-candidate id (`all_pred = all_pred[self.candidate_ids]`); it
is applied here explicitly because for PRIME the pool is every node, so an out-of-range id would
raise IndexError inside the upstream code instead of being filtered.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

# torch and torchmetrics are imported here, at module level, on purpose. The task emitter parses
# this file only -- not the modules it imports -- to decide which packages the verifier image
# installs. An import that appeared only in _stark_qa_evaluator.py would never be installed, and
# a missing package in the verifier cannot be told from a wrong answer: a correct answer would
# score 0.0.
try:
    import torch
    import torchmetrics  # noqa: F401  # used by the vendored grader; named so it gets installed
except Exception:                                                    # pragma: no cover
    torch = None

OFFICIAL_GRADER_FILE = "_stark_qa_evaluator.py"
SCORER_SOURCE = ("snap-stanford/stark @b246b9490b1dc216892ce78303140014506932c1 "
                 "stark_qa/evaluator.py::Evaluator.evaluate, vendored verbatim as "
                 "_stark_qa_evaluator.py and called, not reimplemented")
LEADERBOARD_SOURCE = ("hf-space snap-stanford/stark-leaderboard "
                      "@a4853d13040afec21215dfa629a7683825c46041 app.py lines 166, 181-185, 207")

# app.py line 207.
OFFICIAL_METRICS = ["hit@1", "hit@5", "recall@20", "mrr"]
# The column in which published systems report their results.
HEADLINE_METRIC = "hit@1"
# app.py line 166.
TOP_K = 100
# app.py lines 181-185.
CANDIDATE_RANGES = {
    "amazon": (0, 957192),
    "mag": (1172724, 1872968),
    "prime": (0, 129375),
}
DEFAULT_DATASET = "prime"

_OFFICIAL = None
_POOLS: dict[str, list] = {}


def _official():
    """Load the copied upstream module by path, so it works from /tests and from a checkout."""
    global _OFFICIAL
    if _OFFICIAL is None:
        path = Path(__file__).resolve().parent / OFFICIAL_GRADER_FILE
        spec = importlib.util.spec_from_file_location("_stark_qa_official", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _OFFICIAL = mod
    return _OFFICIAL


def _pool(dataset: str) -> list:
    if dataset not in _POOLS:
        lo, hi = CANDIDATE_RANGES[dataset]
        _POOLS[dataset] = [i for i in range(lo, hi)]
    return _POOLS[dataset]


def _parse_ranked(value: Any) -> tuple[list[int], str]:
    """The submitted ranking, as a list of ints, plus how it was read."""
    if value is None:
        return [], "missing"
    items: Any = None
    mode = "list"
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        items, mode = [value], "scalar"
    elif isinstance(value, str):
        text = value.strip()
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
            except Exception:
                continue
            if isinstance(parsed, (list, tuple)):
                items, mode = list(parsed), "json-string"
                break
        if items is None:
            # A bare "12, 34, 56" or a sentence with the ids in it. Recorded as a distinct mode
            # so that a run which depends on it can be recognised.
            items, mode = re.findall(r"-?\d+", text), "regex-string"
    if items is None:
        return [], "unparseable"

    out: list[int] = []
    for x in items:
        if isinstance(x, bool):
            continue
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out, mode


def _zero_metrics() -> dict[str, float]:
    return {m: 0.0 for m in OFFICIAL_METRICS}


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    dataset = ir.get("dataset") or ir.get("domain") or DEFAULT_DATASET
    lo, hi = CANDIDATE_RANGES[dataset]
    answer_ids = [int(a) for a in (ir.get("answer_ids") or [])]

    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}
    raw = next((fk[k] for k in ("ranked_ids", "answer_ids", "predictions", "answer")
                if fk.get(k) is not None), None)
    submitted, parse_mode = _parse_ranked(raw)

    # app.py line 166: only the first 100 ids are ever scored.
    pred_rank = submitted[:TOP_K]
    in_pool = [i for i in pred_rank if lo <= i < hi]
    n_out_of_pool = len(pred_rank) - len(in_pool)
    n_duplicates = len(in_pool) - len(set(in_pool))

    note = None
    if not answer_ids:
        result, note = _zero_metrics(), "instance carries no gold answer_ids"
    elif torch is None:
        result, note = _zero_metrics(), "preflight: torch is not installed in the verifier image"
    elif not in_pool:
        # The official evaluator would raise on `min(pred)` of an empty tensor. A submission with
        # no scoreable id is worth zero on every metric, which is what an empty ranking earns.
        result = _zero_metrics()
        note = f"no scoreable ids submitted (parse_mode={parse_mode})"
    else:
        # Same comprehension as app.py line 166, so a repeated id keeps its last position --
        # but with the scores shifted to be strictly positive. The shift is required: without
        # it two of the four metrics are wrong.
        #
        # The leaderboard scores a submission as {id: -i}: 0, -1, -2, ... torchmetrics 1.8.0
        # added `target = torch.where(preds > 0, target, zeros)` to both `retrieval_recall` and
        # `retrieval_reciprocal_rank`: every document whose score is <= 0 is treated as
        # non-relevant. `retrieval_hit_rate` did not get that line. So with the leaderboard's
        # own convention and any torchmetrics >= 1.8, the official evaluator returns correct
        # hit@1 and hit@5 and 0.0 for recall@20 and mrr, on a submission that puts the gold
        # answer first. Wheels 0.11.4, 1.0.3, 1.2.1, 1.4.0, 1.6.0 and 1.7.0 have no such line;
        # 1.8.0 and 1.9.0 do. stark_qa's own pyproject requires `torchmetrics` without a
        # version, so a fresh install gets the filtering version.
        #
        # Scores of len..1 give the identical ranking (strictly decreasing in submitted order),
        # make `min(pred) - 1` equal exactly 0.0, and therefore mark precisely the unsubmitted
        # candidates as non-relevant, which is what both metrics mean. The remaining difference
        # from a torchmetrics before 1.8 is that a gold answer in the unsubmitted tie block no
        # longer contributes; that term is bounded by E[1/rank] over a uniform position in
        # 101..129375, about 7e-5 of MRR, and it can only lower the score.
        n_scored = len(in_pool)
        pred_dict = {in_pool[i]: float(n_scored - i) for i in range(n_scored)}
        evaluator = _official().Evaluator(_pool(dataset))
        result = evaluator.evaluate(pred_dict, torch.LongTensor(answer_ids),
                                    metrics=OFFICIAL_METRICS)

    hit1 = float(result.get(HEADLINE_METRIC, 0.0))
    metrics = {
        "official_metric": HEADLINE_METRIC,
        "scorer_source": SCORER_SOURCE,
        "leaderboard_source": LEADERBOARD_SOURCE,
        "dataset": dataset,
        "query_id": ir.get("query_id"),
        "instance_index": instance_index,
        "n_candidates": hi - lo,
        "n_gold": len(answer_ids),
        "n_submitted": len(submitted),
        "n_scored": len(in_pool),
        "n_out_of_pool": n_out_of_pool,
        "n_duplicate_ids": n_duplicates,
        "parse_mode": parse_mode,
        "note": note,
    }
    for m in OFFICIAL_METRICS:
        metrics[m] = float(result.get(m, 0.0))
    return {
        "correct": hit1 >= 1.0,
        "score": hit1,
        "metrics": metrics,
        "detail": (f"{dataset} query {ir.get('query_id')}: "
                   + ", ".join(f"{m}={metrics[m]:.4f}" for m in OFFICIAL_METRICS)
                   + f" over {hi - lo} candidates from {len(in_pool)} scored ids"
                   + (f" [{note}]" if note else "")),
    }


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts
            if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    n = len(rows)
    d = n or 1

    def mean(metric: str) -> float:
        # app.py line 246: an unweighted mean over queries, then x100 at two decimals
        # (app.py lines 862-865). Divided by the number of instances handed in, never by the
        # number that could be parsed.
        return 100.0 * sum(float(r["metrics"].get(metric, 0.0)) for r in rows) / d

    headline = mean(HEADLINE_METRIC)
    per_dataset: dict[str, dict[str, Any]] = {}
    for r in rows:
        ds = r["metrics"].get("dataset") or DEFAULT_DATASET
        per_dataset.setdefault(ds, {"n": 0, **{m: 0.0 for m in OFFICIAL_METRICS}})
        per_dataset[ds]["n"] += 1
        for m in OFFICIAL_METRICS:
            per_dataset[ds][m] += float(r["metrics"].get(m, 0.0))
    for ds, agg in per_dataset.items():
        for m in OFFICIAL_METRICS:
            agg[m] = round(100.0 * agg[m] / (agg["n"] or 1), 4)

    return {
        "correct": False,
        # The headline is Hit@1 x100, the column of the published PRIME results. Everything
        # else is reported beside it.
        "score": round(headline, 4),
        "metrics": {
            "official_metric": HEADLINE_METRIC,
            "scorer_source": SCORER_SOURCE,
            "hit@1": round(headline, 4),
            **{m: round(mean(m), 4) for m in OFFICIAL_METRICS if m != HEADLINE_METRIC},
            "n": n,
            "per_dataset": per_dataset,
            "n_empty_submissions": sum(1 for r in rows if not r["metrics"].get("n_scored")),
            "n_with_out_of_pool_ids": sum(1 for r in rows
                                          if r["metrics"].get("n_out_of_pool")),
            "n_regex_parsed": sum(1 for r in rows
                                  if r["metrics"].get("parse_mode") == "regex-string"),
            "mean_submitted_len": round(
                sum(int(r["metrics"].get("n_submitted") or 0) for r in rows) / d, 3),
        },
        "detail": (f"hit@1 {headline:.2f} over {n} STaRK-PRIME queries, scored by "
                   f"stark_qa.evaluator.Evaluator over range(129375)"),
    }
