"""Score one Biomni-Eval1 answer with Biomni's own scorer.

Headline metric: per-instance exact match (upstream returns 1.0 or 0.0), reported as
`Overall Avg.`, the unweighted mean over all 433 instances, which is the column the benchmark's
own results table uses.

How the scorer is called. Upstream's BiomniEval1.__init__ downloads the dataset from Hugging
Face, unpinned, at construction time. Inside a verifier that would make every score depend on the
dataset's state on that day, and it fails in a container without network. The class is therefore
built with object.__new__ and never initialised; `_compute_reward(task_name, user_answer,
ground_truth)` is upstream's function, unchanged, and the ground truth comes from the pinned
dataset via instance_result. The scoring is upstream's; only the source of the gold differs.

One parsing step that the questions ask for and upstream does not perform. 100 of the 433
instances (every lab_bench_dbqa and lab_bench_seqqa question) say in their own question text:
"You MUST include the letter of the correct answer within the following tags: [ANSWER] and
[/ANSWER] ... Always answer in exactly this format ... We require this because we use automatic
parsing." `_compute_reward` for those tasks is
`user_answer.strip().upper() == ground_truth.strip().upper()` with no parsing, so the format the
question demands scores 0 against a gold of "A". The wrapper is therefore removed here,
immediately before `_compute_reward`, and only for the `lab_bench*` tasks (the predicate
`_compute_reward` itself branches on), so the other 333 instances are graded exactly as upstream
grades them. This removes decoration the benchmark itself asked for: it cannot turn a wrong
letter into a right one, and a bare letter is read as before. The coding agent and the
purpose-built agent are both graded through this one function.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).parent))

import _official_biomni_eval as official          # noqa: E402
from dataset_adapter import SCORER_SOURCE, SOURCE_URL   # noqa: E402

OFFICIAL_METRIC = "overall_avg"
ANSWER_KEYS = ("answer", "final_answer", "prediction")

# Non-greedy and DOTALL so a multi-line answer is read at its own tags, LAST match so an answer
# that quotes the instruction's own '[ANSWER]<answer>[/ANSWER]' example before giving the letter
# is read at the letter. No match leaves the answer untouched. Applied only where the dataset asks
# for the tags: all 100 tagged prompts are lab_bench_dbqa/lab_bench_seqqa (counted over the pinned
# 433 through dataset_adapter.load_instance) and no other task's prompt mentions them.
ANSWER_TAG = re.compile(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", re.DOTALL)


def _unwrap_answer_tags(text: str) -> str:
    """The last `[ANSWER]...[/ANSWER]` payload, or `text` unchanged when there is no wrapper."""
    found = ANSWER_TAG.findall(text)
    return found[-1] if found else text


def _scorer() -> Any:
    """Upstream's evaluator without its network-fetching __init__."""
    return object.__new__(official.BiomniEval1)


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}

    raw, used_key = None, None
    for k in ANSWER_KEYS:
        if fk.get(k) is not None:
            raw, used_key = fk[k], k
            break

    task = str(ir.get("task_name") or "")
    gold = str(ir.get("answer") or "")

    score, err, scored = 0.0, None, None
    if raw is not None and str(raw).strip():
        # The answer as written is kept in `raw_prediction`; only what is handed to upstream's
        # comparison is unwrapped, so the record still shows exactly what the agent produced.
        scored = _unwrap_answer_tags(str(raw)) if task.startswith("lab_bench") else str(raw)
        try:
            score = float(_scorer()._compute_reward(task, scored, gold))
        except Exception as e:
            # A scorer that raises is not a zero, it is an unscored instance. Recording the
            # exception keeps that distinguishable in aggregate() instead of averaging it in
            # as if the agent had been wrong.
            err = f"{type(e).__name__}: {e}"

    return {
        "correct": bool(score >= 1.0),
        "score": score,
        "metrics": {
            "pattern": "biomni-eval1-official-exact-match",
            "scorer_source": SCORER_SOURCE,
            "source_url": SOURCE_URL,
            "headline_metric": OFFICIAL_METRIC,
            "task_name": task,
            "task_instance_id": ir.get("task_instance_id"),
            "biomni_instance_id": ir.get("biomni_instance_id"),
            "ground_truth": gold,
            "raw_prediction": str(raw)[:300] if raw is not None else None,
            "scored_prediction": scored[:300] if scored is not None else None,
            "answer_tag_unwrapped": scored is not None and scored != str(raw),
            "answer_key_used": used_key,
            "answer_missing": raw is None,
            "scorer_error": err,
            "instance_index": instance_index,
        },
        "detail": (f"biomni[{task}] gold={gold!r} pred={str(raw)[:60]!r}"
                   + (f" -> [ANSWER] unwrapped to {scored[:60]!r}"
                      if scored is not None and scored != str(raw) else "")
                   + f" -> {score}"
                   + (f"  SCORER RAISED {err}" if err else "")),
    }


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts
            if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    if not rows:
        return {"headline_metric": OFFICIAL_METRIC, "n": 0}

    by_task: dict[str, list] = defaultdict(list)
    for r in rows:
        by_task[str(r["metrics"].get("task_name"))].append(r)

    errs = [r for r in rows if r["metrics"].get("scorer_error")]
    out = {
        "headline_metric": OFFICIAL_METRIC,
        "scorer_source": SCORER_SOURCE,
        "n": len(rows),
        "overall_avg": _mean([r.get("score") for r in rows]),
        "n_scorer_errors": len(errs),
        "by_task": {t: {"n": len(g), "avg": _mean([r.get("score") for r in g])}
                    for t, g in sorted(by_task.items())},
    }
    if errs:
        out["scorer_errors"] = sorted({str(r["metrics"]["scorer_error"])[:120] for r in errs})
    # Upstream's own table reports the unweighted mean over instances, not the mean of per-task
    # means; the two differ here because task sizes range from 10 to 50.
    out["macro_avg_over_tasks"] = _mean([v["avg"] for v in out["by_task"].values()])

    # patient_gene_detection is scored by INTERSECTION with no precision penalty
    # (_compute_reward: `if predicted_genes and set(true_genes) & set(predicted_genes)`), and its
    # candidate genes are listed in its own prompt. Submitting every candidate scores 50/50 with
    # no reasoning at all, so those 50 instances (11.5% of the benchmark) are free marks in every
    # published Overall Avg. on this benchmark. The headline stays upstream's so that it stays
    # comparable; this second figure excludes them.
    kept = [r for r in rows if r["metrics"].get("task_name") != "patient_gene_detection"]
    out["overall_avg_excluding_patient_gene_detection"] = _mean([r.get("score") for r in kept])
    out["n_excluding_patient_gene_detection"] = len(kept)
    return out
