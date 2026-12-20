#!/usr/bin/env python3
"""Score DataSTORM's InsightBench records with the benchmark's own evaluator.

    score.py --benchmark insightbench --run DIR --out scores.jsonl [--only 0,1,2]
    score.py --benchmark insightbench --released DIR --out scores.jsonl [--only 0,1,2]

Reads the per-instance record.json files datastorm_run.py writes under <run>/records (any directory
of <i>/record.json with an `insights` list works) and puts each through the identical `evaluate()`
that scores the coding agent: the vendored InsightBench G-Eval judge, Eq. 1 insight-level recall,
the same insight budget (INSIGHTBENCH_INSIGHT_BUDGET, default 90), the same judge model
(INSIGHTBENCH_JUDGE_MODEL) on the same endpoint. `summary` is passed as the empty string:
DataSTORM's published summary column comes from a separate summariser over its insights, which is
not part of the system, so no summary-level number is produced for it here.

`--released` reads DataSTORM's PUBLISHED per-dataset predictions instead of a run:
`results/insight_bench/scores/pred_gt_<n>.json` in stanford-oval/DataSTORM, one file per flag-n,
each carrying `predicted_insights` beside the authors' own `score_insights`. Instance i is flag i+1
(dataset_adapter.load_instance), and the file's `dataset_id` is checked against it. The authors'
score is carried through as `comparator_run.published_score_insights` so the two gradings of the
same insights can be read side by side.

The judge needs OPENAI_API_KEY / OPENAI_BASE_URL in the environment, exactly as the verifier does.
Output: <out> (one line per instance: id, score, correct, answer, and the evaluator's verdict with
the record's provenance under `comparator_run`), and beside it verdicts.jsonl (the verdicts alone)
and <out stem>.aggregate.json (evaluator.aggregate over them; scores.aggregate.json for
scores.jsonl). `correct` is null: the score is graded. An instance without a record folder has no
line, unless --only names it; it is then graded with an empty list of insights.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from compare.paths import benchmark_dir  # noqa: E402


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=["insightbench"])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="run directory; its records/<i>/record.json come from datastorm_run.py")
    src.add_argument("--released", type=Path, help="DataSTORM's results/insight_bench/scores directory")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", required=True, type=Path, help="scores.jsonl")
    a = ap.parse_args()
    a.records = None if a.run is None else (a.run / "records" if (a.run / "records").is_dir() else a.run)
    SPEC = benchmark_dir(a.benchmark)
    if not (os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_BASE_URL")):
        print("the judge needs OPENAI_API_KEY and OPENAI_BASE_URL", file=sys.stderr); return 2
    A = _load(SPEC / "dataset_adapter.py", "insightbench_adapter")
    E = _load(SPEC / "evaluator.py", "insightbench_evaluator")
    if a.only:
        idx = [int(x) for x in a.only.split(",")]
    elif a.released is not None:
        idx = sorted(int(p.stem.split("_")[-1]) - 1 for p in a.released.glob("pred_gt_*.json"))
    else:
        idx = sorted(int(p.name) for p in a.records.iterdir() if p.is_dir() and p.name.isdigit()
                     and (p / "record.json").is_file())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    verdicts = []
    with (a.out.parent / "verdicts.jsonl").open("w", encoding="utf-8") as vf, a.out.open("w", encoding="utf-8") as sf:
        for i in idx:
            if a.released is not None:
                rp = a.released / f"pred_gt_{i + 1}.json"
                pub = json.loads(rp.read_text(encoding="utf-8"))
                if int(pub.get("dataset_id", -1)) != i + 1:
                    raise SystemExit(f"{rp}: dataset_id {pub.get('dataset_id')!r} is not flag-{i + 1}")
                rec = {"instance": i, "flag": i + 1, "success": True, "error": None,
                       "insights": [str(x) for x in (pub.get("predicted_insights") or [])],
                       "source": "released", "released_file": str(rp),
                       "published_score_insights": pub.get("score_insights")}
            else:
                rp = a.records / str(i) / "record.json"
                rec = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {"instance": i, "success": False,
                                                                                       "error": "no record.json", "insights": []}
            ir = A.load_instance(i)["instance_result"]
            ws = tempfile.mkdtemp(prefix="ib_score_")
            fk = {"insights": rec.get("insights") or [], "summary": ""}
            v = E.evaluate(ws, fk, ir, instance_index=i)
            v["comparator_run"] = {k: rec.get(k) for k in ("instance", "flag", "goal", "model", "reasoning_effort",
                                                            "rc", "elapsed_s", "n_nodes", "success", "error", "tree_path",
                                                            "source", "released_file", "published_score_insights")}
            v["comparator_run"]["n_insights"] = len(rec.get("insights") or [])
            vf.write(json.dumps(v, ensure_ascii=False, default=str) + "\n"); vf.flush()
            sf.write(json.dumps({"id": i, "score": v["score"], "correct": None, "answer": fk["insights"], "verdict": v},
                                ensure_ascii=False, default=str) + "\n"); sf.flush()
            verdicts.append(v)
            m = v["metrics"]
            print(f"  [{i:3d}] flag-{rec.get('flag')} insights={len(rec.get('insights') or [])} score={v['score']} "
                  f"judge={m.get('judge_model')} stage={m.get('stage','ok')} " + (v.get("detail", "")[:100] if not v["score"] else ""),
                  flush=True)
    agg = E.aggregate(verdicts)
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({"n": len(verdicts), "score": agg.get("score"), "detail": str(agg.get("detail", ""))[:200]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
