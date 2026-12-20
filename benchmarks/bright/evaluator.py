"""Grader for BRIGHT: the benchmark's own trec_eval nDCG@10.

BRIGHT scores with pytrec_eval, not a hand-rolled formula. From xlang-ai/BRIGHT retrievers.py
::calculate_retrieval_metrics (which the repo notes is BEIR's evaluation "which is just using the
trec eval"):

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {map_string, ndcg_string, recall_string, ...})
    scores = evaluator.evaluate(results)
    ndcg[f"NDCG@{k}"] += scores[query_id]["ndcg_cut_" + str(k)]

and run.py builds the qrels as binary from gold_ids, asserting that no excluded id appears in
either the run or the qrels. Both are reproduced here rather than approximated: trec_eval's
ndcg_cut has specific conventions for ties and for the ideal ranking, and a reimplementation
could disagree with the published BRIGHT numbers.

The headline is a macro average over domains, not a micro average over queries. Table 3 of the
RARG paper (arXiv:2607.24223) reports an Avg. column that is the unweighted mean of the four
per-domain scores: its RARG+ row reads 66.70 / 62.16 / 37.23 / 47.34 and
(66.70 + 62.16 + 37.23 + 47.34) / 4 = 53.3575, printed as 53.36. Since the four domains have
103/116/103/101 queries, macro and micro differ, so aggregate() reports macro as the primary and
micro alongside it.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

SCORER_SOURCE = ("xlang-ai/BRIGHT @main retrievers.py::calculate_retrieval_metrics "
                 "(pytrec_eval RelevanceEvaluator, ndcg_cut.10) with run.py's binary qrels")
TOP_K = 10
DOMAIN_ORDER = ("biology", "earth_science", "economics", "robotics")


def _as_id_list(v: Any) -> list[str]:
    """Accept a list, or a newline / comma separated string, and keep order."""
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        items = [str(x).strip() for x in v]
    else:
        s = str(v).strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                import ast
                parsed = ast.literal_eval(s)
                if isinstance(parsed, (list, tuple)):
                    return [str(x).strip().strip("\"'") for x in parsed if str(x).strip()]
            except Exception:
                pass
        sep = "\n" if "\n" in s else ","
        items = [p.strip() for p in s.split(sep)]
    out, seen = [], set()
    for it in items:
        it = it.strip().strip("\"'").strip()
        if it and it not in seen:      # trec_eval ignores a repeated docid; dedupe keeping first rank
            seen.add(it)
            out.append(it)
    return out


def _preflight(reason: str, extra: Mapping[str, Any]) -> dict[str, Any]:
    m = {"stage": "preflight", "scorer_source": SCORER_SOURCE, "preflight_reason": reason}
    m.update(extra)
    return {"correct": False, "score": 0.0, "metrics": m,
            "detail": f"preflight: nDCG@10 could not be computed ({reason})"}


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}
    qid = str(ir.get("query_id") or instance_index)
    gold = [str(g) for g in (ir.get("gold_ids") or [])]
    excluded = {str(x) for x in (ir.get("excluded_ids") or [])}
    carried = {"domain": ir.get("domain"), "query_id": qid, "n_gold": len(gold),
               "instance_index": instance_index}
    if not gold:
        return _preflight("instance_result carries no gold_ids", carried)

    ranked = next((_as_id_list(fk[k]) for k in
                   ("ranked_ids", "ranked_documents", "documents", "doc_ids", "answer", "final_answer")
                   if fk.get(k) is not None), [])
    # run.py asserts no excluded id reaches the run; enforce it rather than assert on it.
    dropped = [d for d in ranked if d in excluded]
    ranked = [d for d in ranked if d not in excluded]
    truncated = len(ranked) > TOP_K
    ranked = ranked[:TOP_K]

    try:
        import pytrec_eval
    except Exception as exc:  # noqa: BLE001
        return _preflight(f"pytrec_eval unavailable: {exc!r}", carried)

    qrels = {qid: {g: 1 for g in gold}}
    # Descending scores preserve the submitted order; trec_eval breaks ties by docid, so distinct
    # scores are what keep the agent's ranking intact.
    run = {qid: {d: float(TOP_K - i) for i, d in enumerate(ranked)}}
    if not ranked:
        run = {qid: {"__empty__": 0.0}}
    try:
        res = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10", "P.10"}).evaluate(run)
    except Exception as exc:  # noqa: BLE001
        return _preflight(f"pytrec_eval failed: {type(exc).__name__}: {exc}", carried)
    s = res.get(qid, {})
    ndcg = float(s.get("ndcg_cut_10", 0.0))
    n_hit = len(set(ranked) & set(gold))
    return {"correct": bool(ndcg >= 1.0), "score": ndcg,
            "metrics": {"pattern": "bright-trec-ndcg10", "scorer_source": SCORER_SOURCE,
                        "ndcg_at_10": round(ndcg, 6),
                        "recall_at_10": round(float(s.get("recall_10", 0.0)), 6),
                        "precision_at_10": round(float(s.get("P_10", 0.0)), 6),
                        "n_returned": len(ranked), "n_hit": n_hit,
                        "n_excluded_dropped": len(dropped),
                        "over_k_truncated": truncated, **carried},
            "detail": f"nDCG@10 {ndcg:.4f} ({n_hit}/{len(gold)} gold in top {len(ranked)})"}


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    scored = [r for r in rows if r["metrics"].get("stage") != "preflight"]
    pre = len(rows) - len(scored)
    if not scored:
        return {"correct": False, "score": 0.0,
                "metrics": {"stage": "preflight", "scorer_source": SCORER_SOURCE,
                            "n_preflight": pre, "n": len(rows)},
                "detail": f"all {len(rows)} instances are preflight"}

    def mean(sub, key="ndcg_at_10"):
        return 100.0 * sum(float(r["metrics"].get(key) or 0.0) for r in sub) / len(sub) if sub else None

    per_domain, n_per_domain = {}, {}
    for d in DOMAIN_ORDER:
        sub = [r for r in scored if r["metrics"].get("domain") == d]
        if sub:
            per_domain[d] = round(mean(sub), 4)
            n_per_domain[d] = len(sub)
    macro = round(sum(per_domain.values()) / len(per_domain), 4) if per_domain else None
    micro = round(mean(scored), 4)
    return {"correct": False, "score": macro if macro is not None else micro,
            "metrics": {
                "official_metric": "nDCG@10",
                "scorer_source": SCORER_SOURCE,
                # The column the RARG paper reports: the unweighted mean of the four domains.
                "ndcg_at_10_macro_over_domains": macro,
                "ndcg_at_10_micro_over_queries": micro,
                "per_domain": per_domain, "n_per_domain": n_per_domain,
                "n": len(scored), "n_preflight": pre,
                "recall_at_10_micro": round(mean(scored, "recall_at_10"), 4),
                "n_empty_submissions": sum(1 for r in scored if not r["metrics"].get("n_returned")),
                "n_over_k_truncated": sum(1 for r in scored if r["metrics"].get("over_k_truncated")),
                "n_excluded_dropped": sum(int(r["metrics"].get("n_excluded_dropped") or 0) for r in scored),
            },
            "detail": (f"nDCG@10 macro {macro} over {len(per_domain)} domains "
                       f"(micro {micro} over {len(scored)} queries); per domain {per_domain}")}
