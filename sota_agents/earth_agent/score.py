#!/usr/bin/env python3
"""Score an Earth-Agent run on EarthBench with the denominator pinned to the requested ids.

    score.py --benchmark earthbench --run DIR --out scores.jsonl [--ids IDS.json | --only 82,126,221]

WHY THE DENOMINATOR IS PINNED
-----------------------------
  * THE OFFICIAL DENOMINATOR FLOATS. The official `calculate_accuracy` computes
    `correct_answers / evaluated_questions` and `continue`s past a question with no prediction
    BEFORE incrementing the denominator, so a run that fails to answer is flattered. The
    benchmark's `evaluator.aggregate()` fixes this by pinning at the full 247 -- right for a full
    run, wrong for a sample. Here the denominator is the number of REQUESTED ids (--ids, --only, or
    the ids the run was prepared for, <run>/inputs/ids.txt), and every requested id that produced
    no record or no answer is a 0 inside it.
  * THE SHIPPED CLI DEFAULTS TO THE [188:] RGB SLICE. Nothing here runs `evaluate/end_to_end.py`;
    the vendored `_official_end_to_end.py` (the `_single` variant, `[:]`) is called PER INSTANCE
    through the benchmark's `evaluator.evaluate`, exactly as the coding agent is scored.
  * THE EXTRACTION STEP. Upstream's per-question rewrite runs on the small model
    (`earthbench_polish.py`, inside the sandbox) and each row records whether the official
    extractor's branch 2 would have fired without it. This scorer reads those `polish.json` files,
    scores the polished text as upstream's own pipeline does (`calculate_accuracy` itself falls
    back to a `polished_answer` field), and reports the raw and deterministic-stand-in variants
    beside it so the extractor's contribution is a number rather than a claim.

Gold is read here, so this runs ON THE HOST, after the sandbox has exited -- never inside it.

Output: <out>, one line per requested id: `id`, `score` and `correct` (the extraction step's
output against the scorer's key), `answer` (that text), `keys_disagree` (the repository's two gold
keys differ on this question; the paper's row is the subset where they agree),
`correct_vs_whitelist`, and the raw and stand-in variants. Every requested id has a line; one
without a record or an answer is a line with score 0. Beside it: verdicts.jsonl (the evaluator's
verdicts) and <out stem>.aggregate.json (all the summary numbers; scores.aggregate.json for
scores.jsonl).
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
KEY1 = "extracted_tool_calls_GT.json::final_answer (the scorer's key; the only one that reproduces 65.59)"
KEY2 = "benchmark/question.json::evaluation[i].gt_answer.whitelist (reported, never the bar)"


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _acc(correct: int, n: int) -> float | None:
    return round(100.0 * correct / n, 4) if n else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=["earthbench"])
    ap.add_argument("--run", required=True, type=Path, help="run directory; records are in <run>/records")
    ap.add_argument("--out", required=True, type=Path, help="scores.jsonl")
    ap.add_argument("--ids", type=Path, default=None, help="ids file: a JSON list, or an object with draw_order / ids")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    a.records = a.run / "records" if (a.run / "records").is_dir() else a.run
    SPEC = benchmark_dir(a.benchmark)

    # --- the requested ids ARE the denominator ----------------------------------------------
    drawn = None
    if a.only:
        ids = [int(x) for x in a.only.split(",")]
    elif a.ids:
        drawn = json.loads(a.ids.read_text(encoding="utf-8"))
        ids = [int(x) for x in (drawn if isinstance(drawn, list) else (drawn.get("draw_order") or drawn["ids"]))]
        drawn = drawn if isinstance(drawn, dict) else None
    elif (a.run / "inputs" / "ids.txt").is_file():
        ids = [int(x) for x in (a.run / "inputs" / "ids.txt").read_text().strip().split(",")]
    else:
        print("give --ids or --only (the run directory has no inputs/ids.txt)", file=sys.stderr)
        return 2
    n = len(ids)

    A = _load(SPEC / "dataset_adapter.py", "earthbench_adapter")
    E = _load(SPEC / "evaluator.py", "earthbench_evaluator")
    S = _load(HERE.parent / "answer_normalise.py", "answer_normalise")   # its `normalise`
    a.out.parent.mkdir(parents=True, exist_ok=True)

    variants = ("polished", "raw", "regex")
    verdicts: dict[str, list] = {v: [] for v in variants}
    rows = []
    with (a.out.parent / "verdicts.jsonl").open("w", encoding="utf-8") as vf, a.out.open("w", encoding="utf-8") as sf:
        for i in ids:
            rp = a.records / str(i) / "record.json"
            pp = a.records / str(i) / "polish.json"
            rec = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
            pol = json.loads(pp.read_text(encoding="utf-8")) if pp.is_file() else {}
            ir = A.load_instance(i)["instance_result"]
            raw = rec.get("final_answer")
            texts = {
                # What upstream's own pipeline scores: the extractor's output.
                "polished": (pol.get("final_answer") if pp.is_file() else raw),
                "raw": raw,
                # The deterministic stand-in (answer_normalise.py) for a run in which no extractor
                # ran. Kept as a third column so the extractor's contribution is measurable.
                "regex": (S.normalise(raw) if raw else raw),
            }
            per = {}
            for v in variants:
                t = texts[v]
                fk = {"answer": t} if t else {}
                verdict = E.evaluate(tempfile.mkdtemp(prefix=f"eb_{v}_"), fk, ir, instance_index=i)
                verdicts[v].append(verdict)
                per[v] = {"correct": bool(verdict["correct"]),
                          "correct_vs_whitelist": verdict["metrics"].get("correct_vs_whitelist"),
                          "predicted": verdict["metrics"].get("predicted"),
                          "branch": verdict["metrics"].get("extraction_branch")}
                if v == "polished":
                    verdict["comparator_run"] = {k: rec.get(k) for k in (
                        "instance", "question_id", "subset", "model", "regime", "n_tool_calls",
                        "tools_used", "n_messages", "elapsed_s", "success", "error")}
                    verdict["extraction_step"] = {k: pol.get(k) for k in (
                        "polish_model", "called", "branch_without_polish", "branch2_without_polish",
                        "extractor_path", "params_dropped", "error")}
                    vf.write(json.dumps(verdict, ensure_ascii=False, default=str) + "\n")
            row = {"instance": i, "question_id": ir.get("question_index"), "subset": ir.get("subset"),
                   "has_record": rp.is_file(), "has_polish": pp.is_file(),
                   "answered": bool(raw), "keys_disagree": bool(ir.get("keys_disagree")),
                   "gold_is_letter": bool(ir.get("gold_is_letter")),
                   "ground_truth": ir.get("ground_truth"),
                   "branch2_without_polish": pol.get("branch2_without_polish"),
                   "run_error": rec.get("error"), "polish_error": pol.get("error"), **per}
            rows.append(row)
            sf.write(json.dumps({"id": i, "score": 1.0 if per["polished"]["correct"] else 0.0,
                                 "correct": per["polished"]["correct"], "answer": texts["polished"],
                                 "keys_disagree": row["keys_disagree"],
                                 "correct_vs_whitelist": per["polished"]["correct_vs_whitelist"],
                                 "predicted": per["polished"]["predicted"], "raw": per["raw"], "regex": per["regex"]},
                                ensure_ascii=False, default=str) + "\n")
            print(f"  [{i:3d}] {row['question_id']} {str(row['subset']):9s} gold={row['ground_truth']!r} "
                  f"polished={per['polished']['predicted']!r} {'OK ' if per['polished']['correct'] else 'X  '}"
                  f"(raw={per['raw']['predicted']!r})", flush=True)

    # --- the numbers, every one of them over a denominator that cannot move ------------------
    agree = [r for r in rows if not r["keys_disagree"]]
    def block(sel, label):
        return {"n": len(sel), "denominator": label,
                **{v: {"correct": sum(1 for r in sel if r[v]["correct"]),
                       "accuracy": _acc(sum(1 for r in sel if r[v]["correct"]), len(sel))}
                   for v in variants},
                "key2_whitelist": {
                    v: {"correct": sum(1 for r in sel if r[v]["correct_vs_whitelist"]),
                        "accuracy": _acc(sum(1 for r in sel if r[v]["correct_vs_whitelist"]), len(sel))}
                    for v in variants}}

    subsets = {}
    for name in ("Spectrum", "Products", "RGB"):
        sel = [r for r in rows if r["subset"] == name]
        if sel:
            subsets[name] = block(sel, f"sampled {name} n={len(sel)}")

    n_b2 = sum(1 for r in rows if r["branch2_without_polish"])
    rescued = [r["instance"] for r in rows
               if r["polished"]["correct"] and not r["raw"]["correct"]]
    lost = [r["instance"] for r in rows
            if r["raw"]["correct"] and not r["polished"]["correct"]]
    out = {
        "row": "earthbench",
        "records": str(a.records),
        "ids": ids,
        "n_sampled": n,
        "sample_file": str(a.ids) if a.ids else None,
        "sample_n_full": (drawn or {}).get("n"),
        "of_full_set": (drawn or {}).get("of"),
        "headline": {
            "metric": "End-to-end final-answer Accuracy (%)",
            "scorer": E.SCORER_SOURCE,
            "key": KEY1,
            "answer_text": "the extraction step's output (upstream's own pipeline shape)",
            "correct": sum(1 for r in rows if r["polished"]["correct"]),
            "n": n,
            "accuracy": _acc(sum(1 for r in rows if r["polished"]["correct"]), n),
            "denominator": f"PINNED to the sampled n={n}; an unanswered drawn id is a 0, not a gap",
        },
        "paper_headline_subset": {
            "what": "the questions where the repository's two gold keys AGREE -- the subset the "
                    "paper reports as its row, because there the number cannot "
                    "depend on the choice of key (full set: 218 of 246)",
            **block(agree, f"sampled agreement subset n={len(agree)}"),
        },
        "full_sample": block(rows, f"sampled n={n}"),
        "by_subset": subsets,
        "extraction_step": {
            "ruling": "the agent runs Earth-Agent's own extraction step on "
                      "the small model, and each row records whether the official "
                      "extractor's branch 2 would have fired without it",
            "n_rows": n,
            "n_branch2_without_polish": n_b2,
            "n_needing_the_extractor": n - n_b2,
            "n_correct_only_with_the_extractor": len(rescued),
            "instances_rescued": rescued,
            "n_correct_only_without_the_extractor": len(lost),
            "instances_lost": lost,
            "n_polish_files": sum(1 for r in rows if r["has_polish"]),
            "n_polish_errors": sum(1 for r in rows if r["polish_error"]),
            "asymmetry_note": "the coding agent got the <Answer>X<Answer> format instruction instead of "
                              "an extractor, so these counts are the size of the advantage.",
        },
        "completeness": {
            "n_records": sum(1 for r in rows if r["has_record"]),
            "n_answered": sum(1 for r in rows if r["answered"]),
            "unanswered_instances": [r["instance"] for r in rows if not r["answered"]],
            "run_errors": {r["instance"]: r["run_error"] for r in rows if r["run_error"]},
            "n_gold_not_a_letter": sum(1 for r in rows if not r["gold_is_letter"]),
            "n_keys_disagree": sum(1 for r in rows if r["keys_disagree"]),
        },
        "rows": rows,
        # Kept for cross-reference only: this is the benchmark evaluator's own aggregate, whose
        # denominator is the FULL 247. On a sample it is not the headline and must not be quoted.
        "full_set_aggregate_pinned_247_NOT_the_sample_headline": E.aggregate(verdicts["polished"]),
    }
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    h = out["headline"]
    print(json.dumps({"n_sampled": n, "accuracy_pinned": h["accuracy"],
                      "correct": h["correct"],
                      "agreement_subset": {"n": out["paper_headline_subset"]["n"],
                                           "accuracy": out["paper_headline_subset"]["polished"]["accuracy"]},
                      "raw_no_extractor": out["full_sample"]["raw"]["accuracy"],
                      "rescued_by_extractor": len(rescued),
                      "unanswered": out["completeness"]["unanswered_instances"]},
                     ensure_ascii=False))
    print(f"[score] {a.out}  +  {a.out.with_suffix('.aggregate.json').name}, verdicts.jsonl beside it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
