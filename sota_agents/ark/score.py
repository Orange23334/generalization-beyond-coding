"""Score an ARK run on STaRK-PrimeKG with the benchmark's own evaluator (no model call).

    score.py --benchmark stark --run <dir> --out <scores.jsonl>

How a run is scored. ARK's own eval.py combines the n = 3 agents by flattening their
agent_answer_indices, counting, and sorting by (-count, first_seen); that combined list is the
system's ranking. It is reproduced here exactly and then handed to the benchmark's evaluator
(benchmarks/stark/evaluator.py) as `ranked_ids`, so ARK and the coding agent are graded by the same
instrument (the stark_qa Evaluator over the 129,375 candidate nodes, first 100 ids).

Gold comes from the materialized benchmark instances (STARK_INSTANCES, default
$COMPARE_WORK/instances/stark/_cmp/variables, one `instance_<i>/instance_result.json` each), never from the run:
the records of a run carry "answer_indices": [] because the question file given to the agent has
no answers. The evaluator needs `torch` and `torchmetrics`.

Output: one JSON object per instance with `id`, `score` (Hit@1), `correct`, `answer` (the combined
ranking), the evaluator's `metrics` and `comparator_run`; the aggregate (Hit@1, Hit@5, Recall@20,
MRR) is written beside it as <scores>.aggregate.json.

Origin: `combined()` re-expresses the vote of ARK's eval.py::load_metrics_df (ARK,
https://github.com/mims-harvard/ark, commit 8d3191b9de1ebf05a69ff88821edd08fc050760b; the README
states "ARK is released under the MIT License.", licenses/MIT-ARK.txt). Modified: written anew
for the record format of this recipe; the counting and the ordering rule are upstream's.
"""
import argparse, importlib.util, json, os, sys, tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compare import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--benchmark", required=True)
ap.add_argument("--run", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
if a.benchmark != "stark":
    sys.exit(f"this recipe scores the benchmark stark, not {a.benchmark!r}")
SPEC = paths.benchmark_dir("stark"); GOLD = Path(os.environ.get("STARK_INSTANCES") or paths.INSTANCES / "stark" / "_cmp" / "variables")
_res = sorted((a.run / "experiments" / "prime").glob("graph_explorer_*/test"))
if len(_res) != 1:
    sys.exit(f"expected one results folder under {a.run}/experiments/prime/graph_explorer_*/test, found {len(_res)}")
RES = _res[0]
IDS = json.loads((a.run / "inputs" / "ids.json").read_text()); OUT = a.out
MAX_AGENTS = 3

sys.path.insert(0, str(SPEC))
s = importlib.util.spec_from_file_location("stark_evaluator", SPEC / "evaluator.py")
E = importlib.util.module_from_spec(s); s.loader.exec_module(E)

def combined(rec):
    """ark/eval.py::load_metrics_df, verbatim in behaviour."""
    flat = [i for t in rec.get("trajectories", [])[:MAX_AGENTS] for i in t.get("agent_answer_indices", [])]
    counts, first = Counter(flat), {}
    for k, idx in enumerate(flat):
        first.setdefault(idx, k)
    return sorted(counts.keys(), key=lambda x: (-counts[x], first[x]))

verdicts, missing, disagree, steps = [], 0, 0, []
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as vf:
    for inst, qid in zip(IDS["instances"], IDS["query_ids"]):
        ir = json.loads((GOLD / f"instance_{inst}" / "instance_result.json").read_text(encoding="utf-8"))
        assert int(ir["query_id"]) == qid, (inst, ir["query_id"], qid)
        f = RES / f"{qid}.json"
        if f.is_file():
            rec = json.loads(f.read_text(encoding="utf-8"))
            rank = combined(rec)
            steps += [t.get("steps") for t in rec.get("trajectories", [])[:MAX_AGENTS]]
        else:
            rec, rank = {}, []
            missing += 1
        v = E.evaluate(tempfile.mkdtemp(prefix="stark_score_"), {"ranked_ids": rank}, ir, instance_index=inst)
        # Cross-check against ARK's own hit@1 rule, but only where the record still carries gold.
        # Records written by run.sh carry "answer_indices": [] on purpose (the agent never sees the
        # answer key), so there is nothing to cross-check on those.
        own = None
        if rec.get("answer_indices"):
            own = bool(rank and rank[0] in rec["answer_indices"])
            if float(own) != float(v["metrics"]["hit@1"]):
                disagree += 1
        v["comparator_run"] = {"system": "ARK", "instance": inst, "query_id": qid,
                               "record": f.is_file(), "n_ranked": len(rank),
                               "ark_own_hit1": own, "n_agents": len(rec.get("trajectories", []))}
        vf.write(json.dumps({"id": inst, "answer": rank, **v}, ensure_ascii=False, default=str) + "\n"); vf.flush()
        verdicts.append(v)
        m = v["metrics"]
        print(f"  [{inst:4d}] q{qid} hit@1={m['hit@1']:.0f} hit@5={m['hit@5']:.0f} mrr={m['mrr']:.3f} "
              f"r@20={m['recall@20']:.3f} n_ranked={len(rank)} record={f.is_file()}", flush=True)
agg = E.aggregate(verdicts)
agg["comparator_run"] = {
    "system": "ARK (mims-harvard/ark @8d3191b9de1e + patches 0001-0004)",
    "operating_point": "n_agents 3, max_steps 20, bm25, reasoning_effort medium, /responses",
    "results_dir": str(RES), "n_instances": len(verdicts), "n_missing_records": missing,
    "n_hit1_disagree_with_ark_own_rule": disagree,
    "mean_steps": round(sum(s for s in steps if s) / len(steps), 2) if steps else None,
}
OUT.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str))
m = agg["metrics"]
print(json.dumps({"score_hit@1": agg["score"],
                  **{k: m[k] for k in ("hit@5", "recall@20", "mrr", "n", "n_empty_submissions")},
                  **agg["comparator_run"]}, ensure_ascii=False))
