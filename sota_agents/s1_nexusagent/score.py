#!/usr/bin/env python3
"""Grade S1-NexusAgent records through the benchmark's own evaluator, from the channel the coding agent is graded from.

    score.py --benchmark chembench --run <run dir> --out <run dir>/scores.jsonl

`<run dir>` is the directory `run.sh --out` wrote; its records are `<run dir>/out/<id>.json`.

The answer is read as the paper reads every answer: from the answer file, or else from the final message.

ANSWER FILE: `answer_json`, the /workspace/answer.json the question asked for, collected from the sandbox
by s1_nexusagent_run.py after each question and passed to evaluator.evaluate() exactly as the task's own check
passes the file for the coding agent.

FINAL MESSAGE: the agent's report read through the extraction chain below. It is the reading of a record that
carries no answer file (`answer_json` absent or not a JSON object); a record with an answer file is graded on
the file alone.

`score` and `correct` are the reading the rule selects (`read_from` names it); `answer_file_score` and
`final_message_score` are the two readings side by side.

Output: one JSON object per instance in `--out` (id, score, correct, answer, plus the full verdicts of both
columns) and `<scores>.aggregate.json` beside it (for `scores.jsonl`: `scores.aggregate.json`; the evaluator's
own aggregate over the selected readings and over each reading alone). A record without an answer file is a
line graded on its final message, not a missing line; an instance without a record has no line.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from compare import paths  # noqa: E402

# THE FINAL MESSAGE'S EXTRACTION CHAIN, the benchmark's own required form first.
# `[ANSWER]...[/ANSWER]` leads because it is the format a BENCHMARK QUESTION MANDATES: all 100
# lab_bench_* instances of biomni_eval1 say, in the pinned corpus's own text, "You MUST include the
# letter of the correct answer within the following tags: [ANSWER] and [/ANSWER] ... because we use
# automatic parsing". `ANSWER: <x>` is only the trailer build_questions.py asks the agent for, so where a
# report carries both, the benchmark's requirement is the one that is read. Non-greedy + DOTALL + last
# match, so a report that quotes the instruction's '[ANSWER]<answer>[/ANSWER]' example before
# answering is read at its answer, not at its quotation. Neither pattern can match the other's
# form: `ANSWER\s*[:：]` needs a colon where the bracketed form has `]`.
ANSWER_TAG = re.compile(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", re.DOTALL)
ANSWER_LINE = re.compile(r"ANSWER\s*[:：]\s*(.+)")
EXTRACTORS = (("answer_tag", ANSWER_TAG), ("answer_line", ANSWER_LINE))


def extract_answer(text: str):
    """`(extractor_name, answer)` from a report, or `(None, None)` when it carries neither form.

    An empty capture is still a match -- it is an answer of "", not a missing answer -- so the
    caller distinguishes "found nothing" by the name being None.
    """
    for name, pat in EXTRACTORS:
        found = pat.findall(text)
        if found:
            return name, found[-1].strip().strip("*").strip()
    return None, None


def load_instance_result(slug: str, idx):
    """Gold for one instance, from the BENCHMARK FOLDER, not from the run record.

    The runner is handed a gold-stripped question file (run.sh), so a record carries no `instance_result`,
    and a scorer that reads gold out of the record scores every answer 0. Gold belongs to the benchmark
    definition, which is also where the coding agent's grader takes it from, so this reads it there and the
    record stays gold-free.
    """
    d = paths.benchmark_dir(slug)
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location(f"{slug}_dataset_adapter", d / "dataset_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return (mod.load_instance(int(idx)) or {}).get("instance_result") or {}


def load_evaluator(slug: str):
    d = paths.benchmark_dir(slug)
    sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location(f"{slug}_evaluator", d / "evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["biomni_eval1", "chembench", "matscibench"])
    ap.add_argument("--run", required=True, type=Path, help="the directory run.sh --out wrote")
    ap.add_argument("--out", required=True, type=Path, help="scores.jsonl to write")
    a = ap.parse_args()
    records = a.run / "out" if (a.run / "out").is_dir() else a.run

    ev = load_evaluator(a.benchmark)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows, primary, fallback, counted = [], [], [], []
    for f in sorted(records.glob("*.json"), key=lambda p: (len(p.stem), p.stem)):
        if f.stem.startswith("_"):
            continue
        r = json.loads(f.read_text())
        ir = r.get("instance_result") or {}
        rid = str(r.get("id"))
        idx = ir.get("instance_index", int(rid) if rid.isdigit() else rid)
        spec_ir = load_instance_result(a.benchmark, idx)
        if ir and spec_ir and any(ir.get(k) != spec_ir.get(k) for k in spec_ir):
            print(f"[warn] record {rid}'s instance_result differs from the benchmark's; the benchmark's is used",
                  file=sys.stderr)
        ir = spec_ir or ir
        fk = r.get("answer_json") if isinstance(r.get("answer_json"), dict) else {}
        how, line = extract_answer(str(r.get("answer") or ""))
        fk_line = {(r.get("answer_field") or "answer"): line} if how else {}
        with tempfile.TemporaryDirectory() as ws:
            v = ev.evaluate(ws, fk, ir, instance_index=idx)
            vf = ev.evaluate(ws, fk_line, ir, instance_index=idx)
        primary.append(v)
        fallback.append(vf)
        has_file = isinstance(r.get("answer_json"), dict)
        c = v if has_file else vf
        counted.append(c)
        row = {"id": r.get("id"), "score": c.get("score"), "correct": c.get("correct"),
               "answer": fk.get(r.get("answer_field") or "answer") if has_file else line,
               "read_from": "answer_file" if has_file else "final_message", "run_status": r.get("status"),
               "answer_json_status": r.get("answer_json_status", "not collected"),
               "answer_file_score": v.get("score"), "final_message_score": vf.get("score"),
               "verdict": v, "fallback_verdict": vf}
        # Named only when the bracketed form fired.
        if how == "answer_tag":
            row["fallback_extractor"] = how
        rows.append(row)

    def _agg(vs):
        try:
            return ev.aggregate(vs)
        except Exception as exc:  # the aggregate is reported, never allowed to hide the rows
            return {"aggregate_error": f"{type(exc).__name__}: {exc}"}

    status_counts: dict[str, int] = {}
    for x in rows:
        status_counts[x["answer_json_status"]] = status_counts.get(x["answer_json_status"], 0) + 1
    mean = lambda vs: round(sum(float(v.get("score") or 0) for v in vs) / max(1, len(vs)), 4)
    summary = {"benchmark": a.benchmark, "records": str(records), "n": len(rows), "answer_json_status": status_counts,
               "score": {"mean_score": mean(counted), "aggregate": _agg(counted),
                         "read_from_final_message": sum(1 for x in rows if x["read_from"] == "final_message")},
               "answer_file_only": {"mean_score": mean(primary), "aggregate": _agg(primary)},
               "final_message_only": {"mean_score": mean(fallback), "aggregate": _agg(fallback)}}
    a.out.write_text("".join(json.dumps(x, ensure_ascii=False, default=repr) + "\n" for x in rows))
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=repr))
    print(json.dumps({k: summary[k] for k in ("benchmark", "n", "answer_json_status")}
                     | {"mean": summary["score"]["mean_score"],
                        "answer_file_only_mean": summary["answer_file_only"]["mean_score"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
