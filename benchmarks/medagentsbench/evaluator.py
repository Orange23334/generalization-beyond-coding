"""Grader for MedAgentsBench (test_hard, 9 subsets, 862 rows).

The verdict is produced by the benchmark's own scorer, not by a re-implementation.
`_official_grader.py` is `output/utils.py` from github.com/gersteinlab/MedicalAgentsBench at commit
79dfe97784f0e8e127703d6317ad5c0974e05f97, and `evaluate` calls its `get_score_from_file` on a
one-element record shaped the way upstream's own runners write one:

    [{"realidx": ..., "answer_idx": <gold>, "predicted_answer": <model>, "cost": 0.0, "time_elapsed": 0.0}]

`cost` and `time_elapsed` are present only because `get_score_from_file` runs its cost and timing
helpers unconditionally; neither touches the verdict. Upstream's comparison is
`gt == pred` where `gt = item.get('answer_idx') or item.get('answer')` -- plain equality on the
option key, no normalization, no case folding, no substring test. A scorer that accepted an answer
merely containing the gold letter would give full credit to an answer that lists every letter.

Where this is stricter than upstream. A bare single-character option key is the benchmark's own
requirement: upstream's baseline runners discard a sample whose predicted answer is not a single
character, so it never enters the scorer's denominator. This evaluator keeps such a sample and
scores it zero. That can only lower a score relative to upstream, never raise it.

Corpus-level metric. The paper's headline is the unweighted mean over the nine subsets, not a mean
over the 862 rows -- checked against its Table 4: GPT-4o-mini CoT
(24.7+14.3+23.3+17.6+26.0+35.7+15.7+7.3+12.3)/9 = 19.66 -> 19.7 as printed. `evaluate` therefore
emits the fields `aggregate` needs (dataset, realidx, gold, predicted) and `aggregate` rebuilds both
the per-subset accuracies and the 9-way macro, deduplicating on realidx exactly as upstream does.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

SCORER_SOURCE = (
    "github.com/gersteinlab/MedicalAgentsBench @79dfe97784f0e8e127703d6317ad5c0974e05f97, "
    "output/utils.py::get_score_from_file, vendored verbatim as _official_grader.py"
)
SUBSETS = ("MedQA", "PubMedQA", "MedMCQA", "MedBullets", "MMLU",
           "MMLU-Pro", "MedExQA", "MedXpertQA-R", "MedXpertQA-U")


def _load_official():
    """The upstream scorer, or the reason it cannot run. Never a substitute for it."""
    path = Path(__file__).resolve().parent / "_official_grader.py"
    if not path.is_file():
        return None, f"missing dependency: {path.name} (the vendored upstream scorer) is not present"
    try:
        import numpy  # noqa: F401  -- get_score_from_file computes np.mean
    except Exception as exc:
        return None, f"missing dependency: numpy is required by the official scorer ({exc})"
    try:
        spec = importlib.util.spec_from_file_location("_medagentsbench_official", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_medagentsbench_official"] = mod
        spec.loader.exec_module(mod)
    except Exception as exc:
        return None, f"missing dependency: could not load the official scorer ({exc})"
    return mod, None


def _predicted(final_kwargs: Any) -> str:
    if isinstance(final_kwargs, Mapping):
        for key in ("answer", "option", "choice", "final_answer"):
            if key in final_kwargs and final_kwargs[key] is not None:
                return str(final_kwargs[key]).strip()
        return ""
    return str(final_kwargs or "").strip()


def _preflight(detail: str, extra: dict[str, Any]) -> dict[str, Any]:
    return {"correct": False, "score": 0.0,
            "metrics": {"stage": "preflight", "scorer_source": SCORER_SOURCE, **extra},
            "detail": detail}


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result or {}
    gold = str(ir.get("answer_idx") or ir.get("answer") or "").strip()
    dataset = str(ir.get("dataset") or "")
    realidx = ir.get("realidx")
    n_options = ir.get("n_options") or len(ir.get("options") or {})
    predicted = _predicted(final_kwargs)

    base = {"pattern": "official-exact-option-key", "scorer_source": SCORER_SOURCE,
            "dataset": dataset, "realidx": realidx, "gold": gold,
            "predicted": predicted, "n_options": n_options,
            "instance_index": instance_index}

    if not gold:
        return _preflight("instance_result carries no gold option key", base)

    official, why = _load_official()
    if official is None:
        return _preflight(why, base)

    record = [{"realidx": realidx if realidx is not None else f"idx{instance_index}",
               "answer_idx": gold, "predicted_answer": predicted,
               "cost": 0.0, "time_elapsed": 0.0}]
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(record, fh)
            tmp = fh.name
        acc, n_scored, _cost, _time = official.get_score_from_file(tmp, "gpt-4o-mini")
    except Exception as exc:
        return _preflight(f"the official scorer raised: {type(exc).__name__}: {exc}", base)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)

    correct = bool(acc == 100.0)
    return {"correct": correct, "score": 1.0 if correct else 0.0,
            "metrics": {**base, "official_acc": float(acc), "n_scored": int(n_scored)},
            "detail": (f"official scorer: {dataset} realidx={realidx} gold={gold!r} "
                       f"predicted={predicted!r} -> {'match' if correct else 'no match'}")}


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-subset accuracy plus the paper's UNWEIGHTED nine-way macro, deduplicated on realidx."""
    by_subset: dict[str, dict[Any, bool]] = defaultdict(dict)
    graded = skipped = 0
    for row in verdicts:
        m = row.get("metrics") if isinstance(row, Mapping) else None
        if not isinstance(m, Mapping):
            continue
        if m.get("stage") == "preflight":
            skipped += 1
            continue
        ds = str(m.get("dataset") or "")
        key = m.get("realidx")
        if key is None:
            key = f"i{m.get('instance_index')}"
        if key in by_subset[ds]:      # upstream deduplicate_data: first occurrence wins
            continue
        by_subset[ds][key] = bool(row.get("correct"))
        graded += 1

    per_subset = {ds: {"accuracy": round(100.0 * sum(v.values()) / len(v), 4), "n": len(v)}
                  for ds, v in by_subset.items() if v}
    present = [s for s in SUBSETS if s in per_subset]
    macro = (sum(per_subset[s]["accuracy"] for s in present) / len(present)) if present else 0.0
    micro_n = sum(per_subset[s]["n"] for s in present)
    micro = (sum(per_subset[s]["accuracy"] * per_subset[s]["n"] for s in present) / micro_n) if micro_n else 0.0
    return {
        "correct": False,
        "score": round(macro, 4),
        "metrics": {
            "official_metric": "unweighted_macro_accuracy_over_9_subsets",
            "scorer_source": SCORER_SOURCE,
            "macro_accuracy": round(macro, 4),
            "micro_accuracy": round(micro, 4),
            "per_subset": per_subset,
            "subsets_present": present,
            "subsets_expected": list(SUBSETS),
            "n_graded": graded,
            "n_preflight_skipped": skipped,
        },
        "detail": (f"unweighted macro over {len(present)}/9 subsets = {macro:.2f} "
                   f"(micro over {micro_n} deduplicated rows = {micro:.2f}); "
                   f"{skipped} trial(s) skipped as ungraded"),
    }
