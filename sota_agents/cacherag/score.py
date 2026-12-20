#!/usr/bin/env python3
"""Score CacheRAG's CRAG answers with the benchmark's own grader.

    score.py --benchmark crag --run <run dir> --out <scores.jsonl> [--only 0,1,2] [--judge MODEL]
    score.py --benchmark crag --files <answer files> --out <scores.jsonl>
    score.py --benchmark crag --out <scores.jsonl>            (the answers upstream released)

`<run dir>` is the folder `run.sh` wrote; its `full-backup-{head,torso,tail}-test-2.jsonl` files
carry interaction_id / question / ground_truth / answer per item, the schema of the files CacheRAG
released for the whole evaluation set (`output/crag/full-backup-*-test-eval.jsonl` in the clone),
which are graded when neither `--run` nor `--files` is given. Every answer is matched to the
benchmark's instance by interaction_id (the benchmark's set is the agent's, id for id), handed to
`benchmarks/crag/evaluator.py::evaluate` as `answer`, and `aggregate()` returns truthfulness,
accuracy, hallucination and missing over the instances exactly as it does for a coding-agent job.
Truthfulness is judge-relative, so the comparison is meaningful only when both agents' answers go
through the same `evaluate()` with the same judge.

The judge comes from CRAG_EVAL_MODEL / JUDGE_MODEL / the evaluator's default, on OPENAI_BASE_URL
with OPENAI_API_KEY; pass the model the coding agent's run was graded with. Every verdict records
the judge id; `scores.aggregate.json` records the set of judge ids seen. The official 75-token Llama-2
trim needs the `tokenizers` package (the pinned `hf-internal-testing/llama-tokenizer` is fetched
once); without it the evaluator falls back to a declared word-count proxy and marks every record,
so check `trim_backend == "llama2_pinned"` before comparing anything.

Beside `scores.jsonl` (one record per instance: id, score = the signed truthfulness of the item,
+1 correct, 0 missing, -1 hallucination) this writes `verdicts.jsonl` and the aggregate,
`<scores>.aggregate.json` (for `scores.jsonl`: `scores.aggregate.json`). Every instance of the
benchmark (or of `--only`) gets a line: for an instance with no answer in the run the evaluator is
called without an answer, and its verdict is the line.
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
sys.path.insert(0, str(HERE.parents[2]))                       # the repository root, for `compare`
from compare.paths import AGENTS, INSTANCES, benchmark_dir     # noqa: E402

SPEC = benchmark_dir("crag")
BUILD = INSTANCES / "crag"                                     # the materialized instances
CLONE = Path(os.environ.get("AGENT_DIR", str(AGENTS / "cacherag")))
RELEASED = [CLONE / "output" / "crag" / f"full-backup-{arm}-test-eval.jsonl" for arm in ("head", "torso", "tail")]


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="crag", choices=["crag"])
    ap.add_argument("--run", type=Path, default=None,
                    help="the run folder run.sh wrote (its full-backup-*-test-2.jsonl files are graded)")
    ap.add_argument("--out", required=True, type=Path,
                    help="scores.jsonl; verdicts.jsonl and <scores>.aggregate.json are written beside it")
    ap.add_argument("--only", default=None)
    ap.add_argument("--judge", default=None, help="sets CRAG_EVAL_MODEL for this run")
    ap.add_argument("--files", nargs="+", default=None, type=Path,
                    help="answer files to grade instead of the released ones (same schema: "
                         "interaction_id/question/ground_truth/answer), e.g. a cacherag_run.py output")
    a = ap.parse_args()
    if a.files is None and a.run is not None:
        a.files = sorted(a.run.glob("full-backup-*-test-2.jsonl"))
        if not a.files:
            print(f"no full-backup-*-test-2.jsonl in {a.run}", file=sys.stderr); return 2
    if a.judge:
        os.environ["CRAG_EVAL_MODEL"] = a.judge
    if not (os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_BASE_URL")):
        print("the judge needs OPENAI_API_KEY and OPENAI_BASE_URL", file=sys.stderr); return 2
    E = _load(SPEC / "evaluator.py", "crag_evaluator")
    released: dict[str, dict] = {}
    for f in (a.files if a.files else RELEASED):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line); released[r["interaction_id"]] = dict(r, _file=f.name)
    variables = BUILD / "_cmp" / "variables"                   # written by compare/harness/materialize.py
    inst_dirs = sorted((p for p in variables.glob("instance_*")), key=lambda p: int(p.name.split("_")[1]))
    if not inst_dirs:
        print(f"no materialized instances under {variables}; materialize the benchmark first", file=sys.stderr); return 2
    idx = set(int(x) for x in a.only.split(",")) if a.only else None
    out_dir = a.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    verdicts, missing = [], []
    with (out_dir / "verdicts.jsonl").open("w", encoding="utf-8") as vf:
        for p in inst_dirs:
            i = int(p.name.split("_")[1])
            if idx is not None and i not in idx:
                continue
            ir = json.loads((p / "instance_result.json").read_text(encoding="utf-8"))
            rec = released.get(ir["interaction_id"])
            if rec is None:
                missing.append(ir["interaction_id"]); rec = {}
            v = E.evaluate(tempfile.mkdtemp(prefix="crag_regrade_"), {"answer": rec.get("answer", "")} if rec else {}, ir, instance_index=i)
            v["comparator_run"] = {"system": "CacheRAG released answers", "file": rec.get("_file"), "interaction_id": ir["interaction_id"],
                                   "released_answer": rec.get("answer"), "released_self_evaluation": rec.get("evaluation")}
            vf.write(json.dumps(v, ensure_ascii=False, default=str) + "\n"); verdicts.append(v)
            m = v["metrics"]
            print(f"  [{i:3d}] {ir.get('popularity'):5s} {ir.get('domain'):8s} {m.get('category')} trim={m.get('trim_backend')} judge={m.get('judge_model')}", flush=True)
    agg = E.aggregate(verdicts)
    a.out.with_suffix(".aggregate.json").write_text(json.dumps({"aggregate": agg, "n_released_unmatched": len(missing), "unmatched": missing[:20]},
                                                       indent=2, ensure_ascii=False, default=str))
    # One record per instance in the common shape of the comparison system. `score` is the signed
    # per-item truthfulness (the benchmark's metric is its mean); None when the grader did not run.
    with a.out.open("w", encoding="utf-8") as sf:
        for v in verdicts:
            m = v["metrics"]
            sf.write(json.dumps({"id": m.get("instance_index"), "interaction_id": m.get("interaction_id"),
                                 "score": m.get("truthfulness"), "correct": v["correct"],
                                 "answer": v["comparator_run"]["released_answer"],
                                 "category": m.get("category"), "judge_model": m.get("judge_model")},
                                ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"n": len(verdicts), "score": agg.get("score"), "detail": str(agg.get("detail", ""))[:220], "unmatched": len(missing)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
