"""Grader for Test of Time (tot_semantic): exact match, by the rule of the REMem evaluation script.

Origin of the scoring rule: REMem, https://github.com/intuit-ai-research/REMem, commit
d87840be922c9815a3c97ec24d9c25e4af5c295a, file examples/tot_semantic_overall_eval.py, lines
116-126. License: Apache-2.0. Modified: the rule is re-expressed as `_official_em` below; nothing
else of the file is copied.

The Test of Time paper announces an evaluation framework, but the dataset repository at the pinned
revision contains data only, and no companion code repository exists. The grader used here is
therefore the code behind the published score of the SOTA agent, REMem's own exact match:

    predicted_answer = sample_data["predicted_answer"]
    if predicted_answer.startswith("E"):
        predicted_answer = remove_spaces_from_prediction(predicted_answer)   # .replace(" ", "")
    exact_match = 1.0 if predicted_answer in gold_answers else 0.0           # gold_answers == [str(label)]

The comparison is byte-for-byte and case-sensitive, and there is no .strip(). That detail matters:
the sibling path in REMem's baselines/tot_semantic_llm.py does strip both sides, and 1,050 of the
2,800 rows (37.5%: event_at_what_time, number_of_events_in_time_interval, relation_duration) have
bare-numeric gold answers where stray whitespace flips the verdict. The stripping variant is
reported as a secondary metric so that the difference is visible.

A more lenient grader (lowercasing, stripping trailing periods, collapsing whitespace,
canonicalising integers) would accept "e11" for "E11" and "01" for "1"; under this rule both score
0, as they do in the REMem script.
"""
from __future__ import annotations
import json, re
from typing import Any, Iterable, Mapping

SCORER_SOURCE = ("intuit-ai-research/REMem @d87840be922c9815a3c97ec24d9c25e4af5c295a "
                 "examples/tot_semantic_overall_eval.py EM path (no strip)")

def _from_kwargs(fk: Any) -> str:
    if isinstance(fk, Mapping):
        for k in ("answer", "final_answer", "prediction"):
            if fk.get(k) is not None: return str(fk[k])
        return ""
    return str(fk or "")

def _official_em(pred: str, gold: str) -> bool:
    if pred.startswith("E"):
        pred = pred.replace(" ", "")           # remove_spaces_from_prediction
    return pred in [str(gold)]                 # gold_answers == [str(label)]

def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result or {}
    gold = str(ir.get("label") or ir.get("answer") or "")
    raw = _from_kwargs(final_kwargs)
    # The prompt demands a JSON object with "explanation" and "answer"; accept either that or a
    # bare string, exactly as the REMem runner does.
    pred = raw
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "answer" in obj:
            pred = str(obj["answer"])
    except Exception:
        pass
    correct = _official_em(pred, gold)
    lenient = pred.strip() == gold.strip()     # the baselines/ path, secondary only
    return {"correct": bool(correct), "score": 1.0 if correct else 0.0,
            "metrics": {"pattern": "remem-exact-match", "scorer_source": SCORER_SOURCE,
                        "gold": gold, "predicted": pred,
                        "question_type": ir.get("question_type"),
                        "graph_gen_algorithm": ir.get("graph_gen_algorithm"),
                        "sorting_type": ir.get("sorting_type"),
                        "em_strict": bool(correct), "em_with_strip": bool(lenient),
                        "instance_index": instance_index},
            "detail": f"EM {pred!r} vs {gold!r} -> {'match' if correct else 'no match'}"}

def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    n = len(rows) or 1
    def group(key):
        out: dict[str, list] = {}
        for r in rows: out.setdefault(str(r["metrics"].get(key) or "?"), []).append(r)
        return {k: {"em": round(100.0*sum(1 for x in v if x.get("correct"))/len(v), 4), "n": len(v)}
                for k, v in out.items()}
    em = 100.0*sum(1 for r in rows if r.get("correct"))/n
    strip_em = 100.0*sum(1 for r in rows if r["metrics"].get("em_with_strip"))/n
    return {"correct": False, "score": round(em, 4),
            "metrics": {"official_metric": "exact_match_micro", "scorer_source": SCORER_SOURCE,
                        "exact_match": round(em, 4), "n": len(rows),
                        "exact_match_with_strip_secondary": round(strip_em, 4),
                        "per_question_type": group("question_type"),
                        "per_graph_gen_algorithm": group("graph_gen_algorithm")},
            "detail": f"EM {em:.2f} over {len(rows)} (with-strip variant {strip_em:.2f})"}
