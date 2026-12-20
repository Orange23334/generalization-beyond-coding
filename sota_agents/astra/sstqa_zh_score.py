#!/usr/bin/env python3
"""Judge one answer column of an ASTRA run on SSTQA (Chinese split) with ASTRA's released Chinese
judge prompt.

    sstqa_zh_score.py --records DIR-or-FILES --ids ids.json --gold <SSTQA-zh/test.jsonl> --out DIR
                      [--field generated_answer|extra_answer|symbolic_answer] [--judge-model M]
                      [--dry-run]

The prompt, the parse rule and the counter for the released parse rule are the ones of the
benchmark folder (`benchmarks/sstqa_zh/_astra_judge_zh.py`), so the coding agent and ASTRA are
graded by the same instrument. `score.py` in this folder calls this script once for the textual
column and once for the symbolic column.

Three differences from the judge in ASTRA's released `evaluate.py::llm_judge`:

1. Temperature. The released code sends `temperature=0`; the paper judges at 0.3. gpt-5 refuses any
   explicit temperature, so none is sent and grading is sampled: a re-grade of the same answers can
   move the score. `SSTQA_JUDGE_TEMPERATURE` sends one explicitly for a judge that accepts it.
2. `max_length=10`. The released code caps the judge reply at 10 tokens. A reasoning model spends a
   10-token budget before any visible text, so the cap is not sent. The call is model + messages.
3. The parse rule. The released code decides with
   `"正确" in result or "correct" in result.lower() or "yes" in result.lower()`.
   "正确" is a substring of "不正确" and "correct" of "incorrect", so both negative verdicts parse
   as positive. The rule is not reproduced. Every row also records `released_rule_verdict` (what the
   released line would have said) and the aggregate reports `n_released_rule_would_differ`.

Alignment. ASTRA's record carries `data_index` (the row index of test.jsonl, which is the instance
id) and the `question` it was asked. Gold comes from the host-side `SSTQA-zh/test.jsonl` by that
index, never from the record, because the run that produced the record was given a copy of the
dataset without labels. A row is refused unless the record's `question` equals the gold row's
`query` (after strip). If a record does carry a non-empty `correct_answer`, it must equal the gold
as well.

Exit code. It answers "did every requested id produce a record and a verdict", and nothing about
how many answers were right. Accuracy is in `aggregate.json`.
    0  every requested id has a record and a verdict
    2  usage / environment (no judge credentials, unreadable gold)
    4  at least one requested id has no record
    5  at least one row could not be graded (judge unreachable or off-contract reply)
    6  at least one row is misaligned (question or gold does not match): the run has no number
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compare.paths import benchmark_dir  # noqa: E402

sys.path.insert(0, str(benchmark_dir("sstqa_zh")))
from _astra_judge_zh import (  # noqa: E402
    JUDGE_PROMPT_ID,
    JUDGE_PROMPT_SOURCE,
    JUDGE_PROMPT_ZH,
    build_prompt,
    released_rule,
    verdict_of,
)

DEFAULT_JUDGE_MODEL = "gpt-5"          # the judge model ASTRA's paper states


def call_judge(client, model: str, prompt: str) -> tuple[Optional[str], Optional[str]]:
    """(text, error). Never raises: a judge that could not be reached is not a wrong answer."""
    kw: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    t = os.environ.get("SSTQA_JUDGE_TEMPERATURE")
    if t:
        kw["temperature"] = float(t)           # difference 1: not sent unless the judge takes it
    try:
        resp = client.chat.completions.create(**kw)
        return (resp.choices[0].message.content or ""), None
    except Exception as exc:                   # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def load_records(paths: list[str]) -> tuple[dict[int, dict], list[str]]:
    """instance index -> question record, over ASTRA's batch_qa_results_*.json files."""
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "batch_qa_results_sstqa_*.json")))
        else:
            files.append(p)
    rows: dict[int, dict] = {}
    for f in files:
        try:
            doc = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception as exc:               # noqa: BLE001
            print(f"  [warn] unreadable record file {f}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for t in doc.get("table_results") or []:
            for q in t.get("results") or []:
                i = int(t["data_index"]) + int(q.get("question_index") or 0)
                q = dict(q)
                q["_table_uid"] = t.get("table_uid")
                q["_file"] = os.path.basename(f)
                q["_table_error"] = t.get("error")
                # a later file for the same id wins only if the earlier one carries no answer
                if i not in rows or not str(rows[i].get("generated_answer") or "").strip():
                    rows[i] = q
    return rows, files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, nargs="+")
    ap.add_argument("--gold", required=True, type=Path, help="the SSTQA-zh test.jsonl with labels (host side)")
    ap.add_argument("--ids", type=Path, help="json carrying {'ids': [...]}: this run's requested ids")
    ap.add_argument("--only", help="comma-separated instance indices, instead of --ids")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--field", default="generated_answer",
                    choices=["generated_answer", "extra_answer", "symbolic_answer"])
    ap.add_argument("--judge-model", default=os.environ.get("SSTQA_JUDGE_MODEL") or os.environ.get("JUDGE_MODEL")
                    or DEFAULT_JUDGE_MODEL)
    ap.add_argument("--dry-run", action="store_true",
                    help="alignment and coverage only; no judge call, no spend")
    a = ap.parse_args()

    gold_rows = [json.loads(l) for l in a.gold.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not gold_rows:
        print(f"refusing: {a.gold} holds no rows", file=sys.stderr)
        return 2
    if any(not str(r.get("label") or "").strip() for r in gold_rows):
        print(f"refusing: {a.gold} is the copy without labels. Point --gold at the dataset source, "
              f"not at the dataset the agent was given.", file=sys.stderr)
        return 2

    if a.ids:
        ids = [int(x) for x in json.loads(a.ids.read_text(encoding="utf-8"))["ids"]]
    elif a.only:
        ids = [int(x) for x in a.only.split(",") if x.strip()]
    else:
        ids = list(range(len(gold_rows)))
    records, files = load_records(a.records)

    base_url = os.environ.get("OPENAI_BASE_URL") or ""
    model = a.judge_model
    client = None
    if not a.dry_run:
        if not (os.environ.get("OPENAI_API_KEY") and base_url):
            print("refusing: the judge needs OPENAI_API_KEY and OPENAI_BASE_URL", file=sys.stderr)
            return 2
        try:
            from openai import OpenAI
        except Exception as exc:
            print(f"refusing: the openai package is not importable in {sys.executable} "
                  f"({type(exc).__name__}: {exc}). Without it every row would come back ungraded. "
                  f"Run this with the agent's own Python environment.",
                  file=sys.stderr)
            return 2
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=base_url)

    a.out.mkdir(parents=True, exist_ok=True)
    verdicts, misaligned, no_record, ungraded = [], [], [], []
    t0 = time.time()
    with (a.out / "verdicts.jsonl").open("w", encoding="utf-8") as vf:
        for i in ids:
            g = gold_rows[i] if 0 <= i < len(gold_rows) else None
            if g is None:
                misaligned.append({"instance": i, "why": "index out of range for the gold file"})
                continue
            rec = records.get(i)
            if rec is None:
                no_record.append(i)
                print(f"  [{i:4d}] NO RECORD", flush=True)
                continue
            q_rec = str(rec.get("question") or "").strip()
            q_gold = str(g.get("query") or "").strip()
            if q_rec != q_gold:
                misaligned.append({"instance": i, "record_question": q_rec[:120],
                                   "gold_question": q_gold[:120], "why": "question text differs"})
                print(f"  [{i:4d}] MISALIGNED (question differs)", flush=True)
                continue
            rec_gold = str(rec.get("correct_answer") or "").strip()
            if rec_gold and rec_gold != str(g.get("label") or "").strip():
                misaligned.append({"instance": i, "record_gold": rec_gold[:120],
                                   "gold": str(g.get("label"))[:120], "why": "correct_answer differs"})
                print(f"  [{i:4d}] MISALIGNED (record gold differs)", flush=True)
                continue
            # None is no answer. Any other value is graded as evaluate.py formats it into the judge
            # prompt: symbolic_answer holds ints and floats, and `or ""` would turn a symbolic 0 into
            # an empty answer that is never judged. generated_answer is always a str.
            raw = rec.get(a.field)
            answer = "" if raw is None else str(raw)
            row = {"sstqa_instance": i, "sstqa_id": g.get("id"), "table_id": g.get("table_id"),
                   "type": g.get("type"), "difficulty": g.get("difficulty"),
                   "judge_model": model, "judge_prompt": JUDGE_PROMPT_ID,
                   "judge_prompt_source": JUDGE_PROMPT_SOURCE,
                   "field": a.field, "answer": answer, "gold": g.get("label"),
                   "generated_answer": rec.get("generated_answer"),
                   "extra_answer": rec.get("extra_answer"),
                   "symbolic_answer": rec.get("symbolic_answer"),
                   "record_file": rec.get("_file"), "table_uid": rec.get("_table_uid")}
            if not answer.strip() or answer.startswith("ERROR"):
                # An error or an empty answer is a wrong answer, not an ungradeable row: the agent
                # had its turn. Same rule as the benchmark evaluator's `answer_missing`.
                row.update({"correct": False, "accuracy": 0, "judge_called": False,
                            "judge_parse": "no_answer", "judge_raw": None,
                            "released_rule_verdict": None})
                verdicts.append(row)
                vf.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                print(f"  [{i:4d}] answer empty/ERROR -> 0", flush=True)
                continue
            prompt = build_prompt(q_gold, str(g.get("label")), answer)
            if a.dry_run:
                row.update({"correct": None, "accuracy": None, "judge_called": False,
                            "judge_parse": "dry_run", "judge_raw": None, "prompt_chars": len(prompt),
                            "released_rule_verdict": None})
                verdicts.append(row)
                vf.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                continue
            text, err = call_judge(client, model, prompt)
            v, how = verdict_of(text)
            row.update({"judge_called": True, "judge_parse": how, "judge_raw": text,
                        "judge_error": err, "released_rule_verdict": released_rule(text)})
            if v is None:
                row.update({"correct": False, "accuracy": None})
                ungraded.append({"instance": i, "why": err or f"off-contract reply {str(text)[:80]!r}"})
            else:
                row.update({"correct": bool(v), "accuracy": int(bool(v))})
            verdicts.append(row)
            vf.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            vf.flush()
            print(f"  [{i:4d}] t{g.get('table_id')} {g.get('type')}/{g.get('difficulty')} "
                  f"gold={str(g.get('label'))[:24]!r} ans={answer[:36]!r} -> "
                  f"{'CORRECT' if row['accuracy'] == 1 else ('UNGRADED' if row['accuracy'] is None else 'incorrect')}",
                  flush=True)

    graded = [r for r in verdicts if isinstance(r.get("accuracy"), int)]
    n_ok = sum(r["accuracy"] for r in graded)
    by = lambda key: {                                                        # noqa: E731
        k: {"n": len(v), "accuracy": round(100 * sum(x["accuracy"] for x in v) / len(v), 2)}
        for k, v in sorted(_group(graded, key).items())}
    agg = {
        "row": "sstqa_zh", "split": "SSTQA-zh", "system": "ASTRA",
        "field": a.field,
        "judge_model": model, "judge_prompt": JUDGE_PROMPT_ID,
        "judge_prompt_source": JUDGE_PROMPT_SOURCE,
        "judge_prompt_sha256": _sha(JUDGE_PROMPT_ZH),
        "k_requested": len(ids), "n_records_found": len(verdicts),
        "n_graded": len(graded), "n_correct": n_ok,
        "accuracy": round(100 * n_ok / len(graded), 2) if graded else None,
        "accuracy_denominator": "graded rows only; rows with no record are not in it: read k_no_record",
        "k_no_record": len(no_record), "ids_no_record": no_record,
        "n_ungraded": len(ungraded), "ungraded": ungraded,
        "n_misaligned": len(misaligned), "misaligned": misaligned,
        "by_type": by("type"), "by_difficulty": by("difficulty"),
        "by_type_difficulty": by(lambda r: f"{r.get('type')}|{r.get('difficulty')}"),
        "n_released_rule_would_differ": sum(
            1 for r in graded if r.get("released_rule_verdict") is not None
            and bool(r["released_rule_verdict"]) != bool(r["accuracy"])),
        "released_rule_note": ("ASTRA's evaluate.py counts '正确' in '不正确' and 'correct' in "
                               "'incorrect' as positive. Not reproduced; the count above is how "
                               "many rows it would have flipped upward on this run."),
        "deviations_declared": [
            "temperature: the released judge sends 0 and the paper 0.3; gpt-5 refuses an explicit "
            "temperature, so none is sent and grading is sampled: a re-grade can move the score",
            "max_length=10 from the released code is not sent (a reasoning model spends it before "
            "any visible text)",
            "the released parse rule is a substring test that reads 不正确/incorrect as positive; a "
            "strict parser is used instead and the difference is counted",
        ],
        "record_files": [os.path.basename(f) for f in files],
        "elapsed_s": round(time.time() - t0, 1),
        "dry_run": bool(a.dry_run),
    }
    (a.out / "aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    (a.out / "judge_prompt.txt").write_text(JUDGE_PROMPT_ZH, encoding="utf-8")
    print(json.dumps({k: agg[k] for k in ("k_requested", "n_records_found", "n_graded", "n_correct",
                                          "accuracy", "k_no_record", "n_ungraded", "n_misaligned",
                                          "judge_model", "judge_prompt",
                                          "n_released_rule_would_differ")},
                     ensure_ascii=False))
    if misaligned:
        return 6
    if no_record:
        return 4
    if ungraded:
        return 5
    return 0


def _group(rows: list[dict], key) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[str(key(r) if callable(key) else r.get(key))].append(r)
    return out


def _sha(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


if __name__ == "__main__":
    raise SystemExit(main())
