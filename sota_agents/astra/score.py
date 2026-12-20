#!/usr/bin/env python3
"""Score an ASTRA run on SSTQA (Chinese split): Adaptive Selection, the configuration the paper reports.

    score.py --benchmark sstqa_zh --run <dir> --out <scores.jsonl>

`<dir>` is the output folder of run.sh. Three steps, the first two with one judge call per answer:

  1. the textual column:  sstqa_zh_score.py --field generated_answer  -> <dir>/score/
  2. the symbolic column: sstqa_zh_score.py --field symbolic_answer   -> <dir>/score_symbolic/
  3. the join, no model call: sstqa_zh_select.py --combine            -> <dir>/select/

An instance is correct iff the answer the selector picked (A = symbolic, B = textual) is judged
correct. Both columns are judged with the judge prompt and parse rule of the benchmark folder
(`benchmarks/sstqa_zh/_astra_judge_zh.py`), on the judge model of the benchmark's run policy
(`JUDGE_MODEL`, default gpt-5). A column whose `verdicts.jsonl` already exists is not judged again.

The gold labels are read from the dataset source (`SSTQA_SOURCE_ROOT`, default
`$COMPARE_WORK/datasets/sstqa_zh`), never from the run folder. The judge is called through
`OPENAI_BASE_URL` / `OPENAI_API_KEY` with the agent's own Python environment (`AGENT_VENV`), which
has the `openai` package.

Output: one JSON object per instance with `id`, `score`, `correct`, `answer` (the picked answer as
it was judged), `pick`, `textual_correct`, `symbolic_correct`. `score` and `correct` are null when
the judge gave no usable verdict on the picked answer.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from compare import paths  # noqa: E402

COLUMNS = (("generated_answer", "score"), ("symbolic_answer", "score_symbolic"))


def _rows(path: Path) -> dict[int, dict]:
    return {int(r["sstqa_instance"]): r
            for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.benchmark != "sstqa_zh":
        print(f"this recipe scores the benchmark sstqa_zh, not {a.benchmark!r}", file=sys.stderr)
        return 2
    run = a.run.resolve()
    ids_file = run / "inputs" / "ids.json"
    source = Path(os.environ.get("SSTQA_SOURCE_ROOT") or paths.DATASETS / "sstqa_zh")
    venv = os.environ.get("AGENT_VENV")
    py = str(Path(venv) / "bin" / "python") if venv else sys.executable

    for field, sub in COLUMNS:
        if (run / sub / "verdicts.jsonl").is_file() and (run / sub / "verdicts.jsonl").stat().st_size:
            print(f"[score] {sub}: verdicts exist, reused")
            continue
        rc = subprocess.run([py, str(HERE / "sstqa_zh_score.py"), "--records", str(run / "records"),
                             "--gold", str(source / "test.jsonl"), "--ids", str(ids_file),
                             "--out", str(run / sub), "--field", field]).returncode
        # 5 = some judge replies were unusable: those rows are counted in aggregate.json and the run
        # still has a number. 4 (an id without a record) and 6 (a misaligned row) mean it has none.
        if rc not in (0, 5):
            print(f"[score] {sub}: sstqa_zh_score.py exited {rc}", file=sys.stderr)
            return rc

    rc = subprocess.run([py, str(HERE / "sstqa_zh_select.py"), "--combine", "--ids", str(ids_file),
                         "--textual", str(run / "score"), "--symbolic", str(run / "score_symbolic"),
                         "--out", str(run / "select")]).returncode
    if rc:
        print(f"[score] the join exited {rc}", file=sys.stderr)
        return rc

    textual, symbolic = _rows(run / "score" / "verdicts.jsonl"), _rows(run / "score_symbolic" / "verdicts.jsonl")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = n_ok = 0
    with a.out.open("w", encoding="utf-8") as fh:
        for r in map(json.loads, (run / "select" / "selection_scored.jsonl").read_text(encoding="utf-8").splitlines()):
            i = int(r["sstqa_instance"])
            picked = symbolic[i] if r["pick"] == "A" else textual[i]
            graded = isinstance(picked.get("accuracy"), int)
            fh.write(json.dumps({"id": i, "score": float(bool(r["correct"])) if graded else None,
                                 "correct": bool(r["correct"]) if graded else None,
                                 "answer": picked.get("answer"), "pick": r["pick"],
                                 "textual_correct": r["textual_correct"],
                                 "symbolic_correct": r["symbolic_correct"]}, ensure_ascii=False) + "\n")
            n += 1
            n_ok += int(bool(r["correct"]) and graded)
    print(json.dumps({"benchmark": a.benchmark, "agent": "astra", "n": n, "n_correct": n_ok,
                      "accuracy": round(100 * n_ok / n, 2) if n else None, "scores": str(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
