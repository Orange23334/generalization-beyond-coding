#!/usr/bin/env python3
"""Extract the answer from the free-text output of a purpose-built agent, as a separate, auditable stage.

    python compare/metering/extract_answers.py --records <dir> [--model <model>] [--dry-run]

Reads the `*.json` records an agent runner wrote (each with the fields `answer`, the agent's
output text, and `question`), adds `extracted_answer` and the evidence for it, and writes them
back. Kept OUT of the runner deliberately: extraction is a judgement the evaluation makes, not
something the agent did, so it belongs in its own stage that can be re-run and re-audited without
paying for the agent again.

## Why extraction is needed at all, and why it is a declared deviation

The coding agent answers through a task signature with a typed `answer` field. There is nothing to
extract. An agent driven through its own CLI returns whatever its report stage produces, which can
be a full markdown report whose shape is set by its own prompt template. The `ANSWER: <x>` line
that build_questions.py appends to the question is not reliably carried through: a report stage
rewrites.

Where an agent ships no extractor of its own, this one is ours and is a deviation. It is also an
asymmetry: the coding agent needs no extraction, the SOTA agent does. The extractor can only help
the SOTA agent (it cannot make a right answer wrong), so the direction is toward the SOTA agent
and must be stated wherever numbers that used it are reported.

## What keeps it honest

- **Two stages, cheapest first.** An explicit `ANSWER:` line is taken verbatim, with no model call.
  Only text without one reaches the model.
- **The extractor never sees the gold.** It is given the report and the benchmark's own required
  answer format, nothing else. It cannot be steered toward a correct answer because it does not
  know one.
- **It may answer NONE.** An extractor that must always produce something will invent. A record
  with `extracted_answer: null` scores as wrong, which is the correct treatment of a report that
  does not contain an answer.
- **Everything is recorded**: which stage fired, the model, and its raw reply. A systematically
  bad extraction is then visible in the records rather than only in the score.
- A report may be in **Chinese regardless of the question's language** (an agent can hard-code
  its locale), so the extractor is told to expect that and to return the answer in the
  benchmark's format, not in the report's language.

The model stage calls OPENAI_BASE_URL with OPENAI_API_KEY (Responses API); the model is --model,
else EXTRACT_MODEL, else BACKBONE_MODEL.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

EXTRACT_PROMPT = """You are extracting a final answer from a report. The report may be in Chinese \
even though the question was in English; that is expected.

REQUIRED ANSWER FORMAT:
{fmt}

Return ONLY the answer, in exactly that format, with no explanation, no punctuation around it and \
no restatement of the question.

If the report does not state a final answer, return exactly: NONE

REPORT:
{report}
"""


def _answer_line(text: str) -> str | None:
    """An explicit `ANSWER:` line, if the report carries one. No model call."""
    hits = re.findall(r"^\s*ANSWER:\s*(.+?)\s*$", text, re.M)
    return hits[-1].strip() if hits else None


def _format_hint(rec: dict) -> str:
    """The benchmark's own answer-format text, cut from the question that was asked.

    Taken from the prompt rather than restated, for the same reason build_questions.py drives the
    real emit path: a restatement is a second source of truth that drifts.
    """
    q = rec.get("question") or ""
    m = re.search(r"REQUIRED ANSWER FORMAT[^\n]*\n(.+?)(?:\n\n|\nQUESTION:|\Z)", q, re.S)
    if m:
        return m.group(1).strip()
    return f"A single value for the field `{rec.get('answer_field') or 'answer'}`."


def extract(rec: dict, client, model: str) -> dict:
    text = rec.get("answer") or ""
    if not text.strip():
        return {"extracted_answer": None, "extraction_stage": "empty output"}

    direct = _answer_line(text)
    if direct:
        return {"extracted_answer": direct, "extraction_stage": "ANSWER: line"}

    if client is None:
        return {"extracted_answer": None, "extraction_stage": "no ANSWER: line, no model given"}

    prompt = EXTRACT_PROMPT.format(fmt=_format_hint(rec), report=text[:60_000])
    resp = client.responses.create(model=model, input=prompt)
    raw = ""
    for item in getattr(resp, "output", []) or []:
        if getattr(item, "type", "") != "message":
            continue
        for c in getattr(item, "content", []) or []:
            raw += getattr(c, "text", "") or ""
    raw = raw.strip()
    return {
        "extracted_answer": None if raw.upper() == "NONE" or not raw else raw,
        "extraction_stage": "model",
        "extraction_model": model,
        "extraction_raw": raw,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--model", default=os.environ.get("EXTRACT_MODEL") or os.environ.get("BACKBONE_MODEL", "gpt-5.6-sol"))
    ap.add_argument("--dry-run", action="store_true", help="print, do not write back")
    ap.add_argument("--no-model", action="store_true",
                    help="ANSWER: lines only; leave the rest unextracted")
    args = ap.parse_args()

    client = None
    if not args.no_model:
        from openai import OpenAI
        base, key = os.environ.get("OPENAI_BASE_URL"), os.environ.get("OPENAI_API_KEY")
        if not base or not key:
            print("OPENAI_BASE_URL / OPENAI_API_KEY not set; use --no-model to skip the "
                  "model stage", file=sys.stderr)
            return 2
        client = OpenAI(base_url=base, api_key=key)

    paths = sorted(p for p in args.records.glob("*.json") if p.stem != "_summary")
    if not paths:
        print(f"no records under {args.records}", file=sys.stderr)
        return 2

    by_stage: dict[str, int] = {}
    for p in paths:
        rec = json.loads(p.read_text(encoding="utf-8"))
        out = extract(rec, client, args.model)
        by_stage[out["extraction_stage"]] = by_stage.get(out["extraction_stage"], 0) + 1
        rec.update(out)
        if not args.dry_run:
            p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  {p.stem:>6}  [{out['extraction_stage']:<28}] "
              f"{str(out['extracted_answer'])[:60]}")

    print(f"\n  {len(paths)} record(s); by stage: {by_stage}")
    none_n = sum(1 for p in paths
                 if json.loads(p.read_text(encoding='utf-8')).get("extracted_answer") is None)
    if none_n:
        print(f"  {none_n} with NO answer extracted -- these score as wrong, which is correct for "
              f"a report that does not state one. If the share is large, the answer contract is "
              f"not reaching the report stage and that is the thing to fix.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
