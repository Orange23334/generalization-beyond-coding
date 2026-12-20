#!/usr/bin/env python3
"""ASTRA's Adaptive Selection stage on SSTQA (Chinese split), run the way the released llm_select.py
runs it.

    sstqa_zh_select.py --records DIR --ids ids.json --out DIR [--model M] [--only i,j] [--dry-run]
    sstqa_zh_select.py --combine --ids ids.json --textual DIR --symbolic DIR --out DIR

ASTRA's SSTQA headline is "Adaptive Selection": a small model is shown the table, the question,
answer A (symbolic) and answer B (textual) and replies "A" or "B"; an item counts as correct iff the
picked answer's judge label is correct. The released llm_select.py hard-codes gpt-4o-mini (the paper
names Qwen3-8B). Here that auxiliary model is the small model (SMALL_MODEL), as the main model is
the backbone model.

Unchanged from the release:
- the prompt, read from the clone's llm_select.py and pinned by sha256 (PROMPT_SHA);
- the client, model_clients.OpenaimodelClient.generate(prompt, temperature=0.7);
- the table, tableqa.sample_from_dataset(index, "sstqa");
- A = symbolic_answer, B = extra_answer;
- the pick rule: "A" anywhere in the upper-cased reply picks A, anything else picks B;
- a call on every item, as llm_select.py makes, so the metered cost is the deployed cost.

Adapted:
1. Inputs. The ASTRA records of this run (one batch_qa_results file per item) instead of
   judge_res/evaluation_results_mmqa_200.json, and the "sstqa" branch of sample_from_dataset instead
   of "mmqa".
2. Model. The small model instead of gpt-4o-mini.
3. Run settings. The main run uses the same client switches: ASTRA_OMIT_TEMPERATURE=1 (the
   endpoint rejects an explicit temperature), ASTRA_REASONING_EFFORT=medium and
   ASTRA_TIMEOUT_MS=600000. run.sh sets the same three here.
4. Failed calls. A call that raises (transport error, HTTP 429) is tried again after 20 s, at most
   3 attempts, and every attempt is logged. A failed call returns no reply, so a retry never
   chooses between replies. The release has no handler: one failure stops the script.

The selector never sees a gold answer. Its process gets the records (correct_answer is blank in
them) and the copy of the dataset without labels, nothing else. --combine joins the picks with the
two judge columns on the host afterwards; both columns come from sstqa_zh_score.py (the released
Chinese judge prompt), --field generated_answer and --field symbolic_answer.
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

CLONE = Path(os.environ.get("ASTRA_CLONE") or os.environ.get("AGENT_DIR") or ".")
DEFAULT_MODEL = os.environ.get("SMALL_MODEL") or "gpt-5.6-luna"
PROMPT_SHA = "7170d996868561a2"  # sha256[:16] of llm_select.py's selector_prompt template (--print-sha)
TEMPERATURE = 0.7                 # llm_select.py's argument; dropped by the client under ASTRA_OMIT_TEMPERATURE=1
ATTEMPTS, WAIT_S = 3, 20


def released_prompt() -> str:
    """llm_select.py's selector_prompt f-string, as a str.format template, byte for byte."""
    src = (CLONE / "llm_select.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "selector_prompt" for t in node.targets):
            parts = []
            for v in node.value.values:
                if isinstance(v, ast.Constant):
                    parts.append(v.value.replace("{", "{{").replace("}", "}}"))
                else:  # a bare {name}: no conversion, no format spec, so str.format renders it the same
                    assert isinstance(v, ast.FormattedValue) and v.conversion == -1 and v.format_spec is None
                    parts.append("{" + v.value.id + "}")
            return "".join(parts)
    raise SystemExit("selector_prompt not found in llm_select.py")


def load_records(root: Path) -> dict:
    """instance index -> record, keyed as sstqa_zh_score.py keys them (data_index + question_index)."""
    rows = {}
    for f in sorted(glob.glob(str(root / "batch_qa_results_sstqa_*.json"))):
        for t in json.load(open(f, encoding="utf-8")).get("table_results", []):
            for q in t.get("results", []):
                i = int(t["data_index"]) + int(q.get("question_index") or 0)
                if i not in rows or not str(rows[i].get("generated_answer") or "").strip():
                    rows[i] = dict(q, _data_index=int(t["data_index"]), _table_uid=t.get("table_uid"),
                                   _file=os.path.basename(f))
    return rows


def select(a) -> int:
    template = released_prompt()
    sha = hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]
    if a.print_sha:
        print(sha); return 0
    if sha != PROMPT_SHA:
        print(f"llm_select.py's prompt hashes to {sha}, not the pinned {PROMPT_SHA}: the release changed. Re-pin deliberately.")
        return 5
    sys.path.insert(0, str(CLONE))
    from tableqa import sample_from_dataset
    ids = [int(x) for x in a.only.split(",")] if a.only else json.load(open(a.ids))["ids"]
    recs = load_records(a.records)
    missing = [i for i in ids if i not in recs]
    if missing:
        print(f"no record for {missing}"); return 4
    model_1 = None
    if not a.dry_run:
        from model_clients import OpenaimodelClient
        model_1 = OpenaimodelClient(model=a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    picks = {"A": 0, "B": 0}; failed = []
    with open(a.out / "selection_rows.jsonl", "a", encoding="utf-8") as fh:
        for k, i in enumerate(ids):
            r = recs[i]
            _, _, table, questions, _, table_uid, _ = sample_from_dataset(r["_data_index"], "sstqa")
            if str(questions[0]).strip() != str(r.get("question") or "").strip() or str(table_uid) != str(r["_table_uid"]):
                print(f"  [{i}] MISALIGNED: dataset row and record disagree"); return 6
            prompt = template.format(table=table, question=r["question"],
                                     answerA=r.get("symbolic_answer"), answerB=r.get("extra_answer"))
            row = {"sstqa_instance": i, "table_uid": table_uid, "record_file": r["_file"], "model": a.model,
                   "prompt_sha": PROMPT_SHA, "prompt_chars": len(prompt),
                   "answerA_symbolic": r.get("symbolic_answer"), "answerB_extra": r.get("extra_answer")}
            if a.dry_run:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n"); continue
            attempts = []
            reply = None
            for n in range(ATTEMPTS):
                t0 = time.time()
                try:
                    response = model_1.generate(prompt, temperature=TEMPERATURE)
                    reply = "".join(list(response)).strip()
                    attempts.append({"ok": True, "s": round(time.time() - t0, 2)})
                    break
                except Exception as e:  # no reply came back, so trying again chooses nothing
                    attempts.append({"ok": False, "s": round(time.time() - t0, 2), "error": f"{type(e).__name__}: {str(e)[:200]}"})
                    if n + 1 < ATTEMPTS:
                        time.sleep(WAIT_S)
            if reply is None:
                failed.append(i)
                pick = None
            else:
                pick = "A" if "A" in reply.upper() else "B"
                picks[pick] += 1
            row.update(reply=reply, pick=pick, attempts=attempts)
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n"); fh.flush()
            print(f"  [{k + 1}/{len(ids)}] instance {i}: {reply!r} -> {pick}", flush=True)
    summary = {"n": len(ids), "model": a.model, "prompt_sha": PROMPT_SHA, "picks": picks, "failed": failed,
               "dry_run": a.dry_run}
    (a.out / ("selection_dryrun.json" if a.dry_run else "selection_calls.json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 3 if failed else 0


def combine(a) -> int:
    """Host side: the picks joined with the two judge columns. No model call."""
    def verdicts(d):
        return {int(v["sstqa_instance"]): v for v in map(json.loads, open(d / "verdicts.jsonl", encoding="utf-8")) if v}
    T, S = verdicts(a.textual), verdicts(a.symbolic)
    P = {int(p["sstqa_instance"]): p for p in map(json.loads, open(a.out / "selection_rows.jsonl", encoding="utf-8"))}
    ids = json.load(open(a.ids))["ids"]
    lost = [i for i in ids if i not in T or i not in S or P.get(i, {}).get("pick") not in ("A", "B")]
    if lost:
        print(f"no textual verdict, symbolic verdict or pick for {lost}"); return 4
    rows = []
    for i in ids:
        t, s, pick = bool(T[i]["correct"]), bool(S[i]["correct"]), P[i]["pick"]
        rows.append({"sstqa_instance": i, "pick": pick, "textual_correct": t, "symbolic_correct": s,
                     "correct": s if pick == "A" else t})
    n = len(rows)
    pct = lambda k: round(100 * sum(1 for r in rows if k(r)) / n, 2)
    summary = {"n": n, "textual_accuracy": pct(lambda r: r["textual_correct"]),
               "symbolic_accuracy": pct(lambda r: r["symbolic_correct"]),
               "oracle_either_correct": pct(lambda r: r["textual_correct"] or r["symbolic_correct"]),
               "only_one_correct": sum(1 for r in rows if r["textual_correct"] != r["symbolic_correct"]),
               "adaptive_selection_accuracy": pct(lambda r: r["correct"]),
               "picks": {p: sum(1 for r in rows if r["pick"] == p) for p in ("A", "B")},
               "picks_where_it_matters": {p: sum(1 for r in rows if r["pick"] == p and r["textual_correct"] != r["symbolic_correct"]) for p in ("A", "B")},
               "selector_model": a.model, "prompt_sha": PROMPT_SHA,
               "textual_column": str(a.textual), "symbolic_column": str(a.symbolic)}
    (a.out / "selection_scored.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (a.out / "selection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--only", help="comma-separated instance indices, instead of --ids")
    ap.add_argument("--out", required=False, type=Path)
    ap.add_argument("--model", default=os.environ.get("SSTQA_SELECTOR_MODEL") or DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true", help="build every prompt, call nothing")
    ap.add_argument("--print-sha", action="store_true")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--textual", type=Path)
    ap.add_argument("--symbolic", type=Path)
    a = ap.parse_args()
    return combine(a) if a.combine else select(a)


if __name__ == "__main__":
    raise SystemExit(main())
