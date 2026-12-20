#!/usr/bin/env python3
"""Score a MoCA-Agent run (financemath or multihiertt) through the benchmark's own evaluator.

    score.py --benchmark financemath|multihiertt --run <run dir> --out <scores.jsonl>

MoCA writes one record per item: `id` (financemath `validation-N`; multihiertt the row `uid`),
`gold_answer`, `agent_answer`, `is_correct` (its own protocol), `code_success`, `abstain`. Alignment is
by id AND by gold value: the record's `id` must be the benchmark instance's question_id / uid and its
`gold_answer` must equal the instance's `answer`, or the instance is refused. `agent_answer` is handed
to the benchmark evaluator as `answer`, so MoCA-Agent is graded by the instrument the coding agent is
graded by (financemath: the official execution-accuracy matcher; multihiertt: MoCA's answers_match as
vendored in the benchmark folder, with the official evaluate.py reported alongside). MoCA's own verdict
is kept beside ours as a cross-check. An instance without a record is scored as a missing answer (0)
and counted in n_missing.

The run directory is the one run.sh wrote: `financemath.jsonl`, or `multihiertt.rehydrated.jsonl`
(real gold answers restored after the gold-free run), and `ids.json` (the instances of the run; all
materialized instances are scored when it is absent).

MultiHiertt only: the paper counts a prediction whose magnitude matches a POSITIVE gold answer as
correct for both agents (the official MultiHiertt scorer drops the sign of the prediction, while
answers_match is sign-sensitive). `correct` and `score` in the output carry that convention;
`evaluator_correct` is the evaluator's verdict before it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

try:
    from compare import paths
except ImportError:                                   # started as a file, outside `python -m compare`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from compare import paths

ID_FIELD = {"financemath": "question_id", "multihiertt": "uid"}
RESULTS = {"financemath": "financemath.jsonl", "multihiertt": "multihiertt.rehydrated.jsonl"}


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _norm(x):
    s = str(x).strip()
    try:
        return f"{float(s):.6g}"
    except ValueError:
        return s.lower()


# --- MultiHiertt sign convention of the paper's metric --------------------------------------------
def _neg(E, s):
    try:
        x = float(E._official_moca()._clean_value(s))
    except Exception:
        return None
    return repr(-x)


def _am(E, pred, gold):
    ok, err = E.moca_correct(pred, gold); assert err is None, err; return bool(ok)


def _gpos(gold):
    try: return float(gold) > 0
    except Exception: return False


def _sb(E, pred, gold):
    # official sign convention (MultiHiertt utils/utils.py::str_to_num strips '-' from the PREDICTION,
    # gold keeps its sign): a prediction whose magnitude matches a POSITIVE gold is accepted; the
    # tolerance of answers_match and every other rule stay as they are.
    if _am(E, pred, gold): return True
    n = _neg(E, pred)
    return _gpos(gold) and n is not None and _am(E, n, gold)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=sorted(ID_FIELD))
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    build = paths.INSTANCES / a.benchmark / "_cmp" / "variables"     # written by compare/harness/materialize.py
    E = _load(paths.benchmark_dir(a.benchmark) / "evaluator.py", f"{a.benchmark}_evaluator")
    results = [a.run / RESULTS[a.benchmark]]
    recs = {}
    for f in results:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line); recs[str(r.get("id"))] = r          # last record per id wins
    inst = sorted(int(p.name.split("_")[1]) for p in build.glob("instance_*"))
    ids_file = a.run / "ids.json"
    if ids_file.exists():
        only = json.loads(ids_file.read_text(encoding="utf-8"))
        inst = [int(x) for x in (only["ids"] if isinstance(only, dict) else only)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    verdicts, missing, refused, agree = [], 0, 0, 0
    with a.out.open("w", encoding="utf-8") as vf:
        for i in inst:
            ir = json.loads((build / f"instance_{i}" / "instance_result.json").read_text(encoding="utf-8"))
            key = str(ir.get(ID_FIELD[a.benchmark]))
            r = recs.get(key)
            ans = None
            if r is None:
                missing += 1
                v = E.evaluate(tempfile.mkdtemp(prefix="moca_"), {}, ir, instance_index=i)
                v["comparator_run"] = {"system": "MoCA-Agent", "instance": i, "id": key, "record": False}
            elif _norm(r.get("gold_answer")) != _norm(ir.get("answer")):
                refused += 1
                v = {"correct": False, "score": 0.0, "metrics": {"stage": "refused"},
                     "detail": f"gold mismatch: MoCA {r.get('gold_answer')!r} vs benchmark {ir.get('answer')!r}"}
                v["comparator_run"] = {"system": "MoCA-Agent", "instance": i, "id": key, "record": True, "refused": True}
            else:
                ans = r.get("agent_answer")
                fk = {"answer": ans} if ans not in (None, "") else {}
                v = E.evaluate(tempfile.mkdtemp(prefix="moca_"), fk, ir, instance_index=i)
                own = str(r.get("is_correct")).lower() == "true"
                agree += int(own == bool(v.get("correct")))
                v["comparator_run"] = {"system": "MoCA-Agent", "instance": i, "id": key, "record": True,
                                       "agent_answer": ans, "moca_is_correct": own, "code_success": r.get("code_success"),
                                       "abstain": r.get("abstain"), "market_confidence": r.get("market_confidence")}
            verdicts.append(v)
            counted = bool(v.get("correct"))
            if a.benchmark == "multihiertt" and v["comparator_run"].get("record") and not v["comparator_run"].get("refused"):
                mm = v["metrics"]
                mpred = str(ans if ans is not None else mm["predicted"])
                counted = _sb(E, mpred, mm["gold_answer"])
            vf.write(json.dumps({"id": i, "score": 1.0 if counted else 0.0, "correct": counted, "answer": ans,
                                 "evaluator_correct": bool(v.get("correct")), "verdict": v},
                                ensure_ascii=False, default=str) + "\n")
    agg = E.aggregate(verdicts) if hasattr(E, "aggregate") else {
        "score": round(100 * sum(v["score"] for v in verdicts) / max(1, len(verdicts)), 4), "n": len(verdicts)}
    agg["comparator_run"] = {"system": "MoCA-Agent", "spec": a.benchmark, "n_instances": len(inst), "n_missing": missing,
                             "n_refused_gold_mismatch": refused, "n_scored": len(inst) - missing - refused,
                             "n_own_verdict_agrees": agree, "results": [str(f) for f in results]}
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({"score": agg.get("score"), **agg["comparator_run"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
