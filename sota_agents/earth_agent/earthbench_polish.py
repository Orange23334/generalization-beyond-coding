#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Earth-Bench's per-question answer-extraction step, wired to an endpoint that exists.

Adapted from Earth-Agent (https://github.com/opendatalab/Earth-Agent, commit
ca1dfaef750654331308a434966d307f1728fd90, MIT License, Copyright (c) 2026 OpenDataLab),
process/polish_answer.py::gpt4o_polish_answer. Modified: endpoint, model and request parameters
(see DEVIATIONS), and the diagnostics written per row.

WHAT THIS IS
------------
`process/polish_answer.py::gpt4o_polish_answer` is the step EVERY published Earth-Bench number
passed through: a per-question GPT-4o call that rewrites the agent's free text into
`<Answer>X<Answer>` before `evaluate/end_to_end*.py` extracts from it (`calculate_accuracy` even
falls back to a `polished_answer` field). Upstream ships it unrunnable -- `BASE_URL = ""  ##TODO:
add the base url`, `API_KEY = ''  ##TODO`.

Here it runs on the small model (EARTHBENCH_POLISH_MODEL, default SMALL_MODEL), and each row
records whether the official extractor's branch 2 (`<Answer>X<Answer>`) would have fired WITHOUT
it. That count is the measure of the asymmetry against the coding agent, which is given the format
instruction in its prompt instead of an extractor.

The prompt, the system message, the two post-extraction regexes and the exception fallback are
upstream's, copied verbatim from the file named above; only `BASE_URL`, `API_KEY` and `model` are
filled in, plus the request-parameter handling described under DEVIATIONS.

WHERE IT RUNS
-------------
INSIDE the sandbox, right after earthagent_run.py, as part of the same run -- so the call goes
through the run's usage meter and through the same egress allowlist. It needs NO gold: the prompt
is the record's own `query` (the exact text the agent was given) and the record's own
`final_answer`. Nothing it reads or writes touches `extracted_tool_calls_GT.json` or
`benchmark/question.json`.

    earthbench_polish.py --records DIR [--only 82,126,221] [--model M] [--out SUMMARY.json]
                         [--dry-run]

Writes `<records>/<i>/polish.json` per instance, upstream's three fields
(`question_id`, `original_answer`, `final_answer`) plus the diagnostics.
`--dry-run` makes NO call and writes NOTHING: it prints the endpoint, the model, the parameters and
the prompt size for each row, which is how this file is checked without spending.

DEVIATIONS from upstream's request, each deliberate and recorded in every polish.json
--------------------------------------------------------------------------------------
* `temperature: 0.1` is NOT sent. The backbone family's endpoints answer 400 "Unsupported value:
  temperature does not support 0.1 with this model. Only the default (1) value is supported". Send
  it with EARTHBENCH_POLISH_TEMPERATURE if the endpoint accepts it. Extraction is therefore SAMPLED,
  not deterministic -- re-polishing the same answers can move a row.
* `max_tokens: 50` is NOT sent. On a reasoning model the budget is spent on reasoning tokens
  before any content is emitted, so a 50-token cap returns an empty string -- a silent
  "unextractable" on every row. EARTHBENCH_POLISH_MAX_TOKENS sends one (as `max_tokens`; if the
  endpoint names `max_completion_tokens` instead, the retry below translates it).
* A 400 that names a parameter we sent drops that parameter and retries once per parameter (at most
  3), recording each drop in `params_dropped`. 429/5xx/timeouts are retried with backoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

DEFAULT_MODEL = os.environ.get("EARTHBENCH_POLISH_MODEL") or os.environ.get("SMALL_MODEL", "gpt-5.6-luna")
UPSTREAM_SOURCE = ("opendatalab/Earth-Agent @ca1dfaef750654331308a434966d307f1728fd90 "
                   "process/polish_answer.py::gpt4o_polish_answer (prompt verbatim; BASE_URL/"
                   "API_KEY/model filled in, see DEVIATIONS)")

# The official extractor's branches, in its order (evaluate/end_to_end_single.py::
# extract_answer_from_text, vendored as _official_end_to_end.py). Reproduced here ONLY to answer
# "would this row have been extracted without the polish step" -- scoring never uses this copy.
_B2 = re.compile(r"<Answer>([A-F])<Answer>", re.IGNORECASE)
_B3 = re.compile(r"<Answer>([A-F])</Answer>", re.IGNORECASE)
_B4 = re.compile(r"\b([A-F])\b")


def official_branch(text: str | None) -> tuple[str, str]:
    """(branch, what the official extractor would return) for `text`, without any polish."""
    if not text:
        return "empty->FAIL", "FAIL"
    if "FAIL" in text:
        return "1:FAIL", "FAIL"
    m = _B2.search(text)
    if m:
        return "2:<Answer>X<Answer>", m.group(1).upper()
    m = _B3.search(text)
    if m:
        return "3:<Answer>X</Answer>", m.group(1).upper()
    m = _B4.findall(text)
    if m:
        return "4:last-standalone-letter", m[-1].upper()
    return "no-match->UNKNOWN", "UNKNOWN"


def build_prompt(question: str, answer: str) -> str:
    """polish_answer.py L24-40, verbatim (f-string body unchanged)."""
    return f"""You are tasked with extracting the final answer from a model's response to a multiple-choice question.

Question:
{question}

Model's Response:
{answer}

Please extract ONLY the final answer from the model's response. The answer should be in the format <Answer>X<Answer> where X is the choice (A, B, C, or D).
If the model provided multiple answers or explanations, extract only the final choice.
If the answer contains something like "D.8.5 K higher", just extract "D".

Return ONLY the answer in this exact format: <Answer>X<Answer>
Do not include any explanation or additional text.
Attention:
The most important thing is:
You just need to extract the normal answer, if the "answer" has some errors, you just need to keep it and don't give me a answer determined by yourself! For example, the model_answer is Sorry, need more steps to process this request. you just need to keep this, don't give me an answer you guess!!!"""


def _base_params(model: str) -> dict:
    p = {"model": model,
         "messages": [
             # polish_answer.py L45, verbatim.
             {"role": "system", "content": "You are a helpful assistant that extracts final answers from model responses."},
             {"role": "user", "content": None},   # filled per row
         ]}
    t = os.environ.get("EARTHBENCH_POLISH_TEMPERATURE")
    if t:
        p["temperature"] = float(t)
    mt = os.environ.get("EARTHBENCH_POLISH_MAX_TOKENS")
    if mt:
        p["max_tokens"] = int(mt)
    return p


def _fallback(answer: str | None) -> str | None:
    """polish_answer.py L72-79, verbatim: the deterministic path taken when the call fails."""
    if answer is None:
        return None
    match = re.search(r"<Answer>([^<]+)<Answer>", answer)
    if match:
        letter_match = re.search(r"([A-D])", match.group(1))
        if letter_match:
            return f"<Answer>{letter_match.group(1)}<Answer>"
    return answer


def polish_one(question: str, answer: str, *, model: str, base_url: str, api_key: str,
               timeout: float, tries: int) -> dict:
    """One extraction call. Returns the record written into polish.json (never raises)."""
    prompt = build_prompt(question, answer)
    params = _base_params(model)
    params["messages"][1]["content"] = prompt
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = f"{base_url.rstrip('/')}/chat/completions"
    out = {"endpoint": url, "model": model, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
           "prompt_chars": len(prompt), "params_dropped": [], "attempts": 0,
           "params_sent": sorted(k for k in params if k != "messages")}
    t0 = time.time()
    last = None
    for _ in range(max(1, tries)):
        out["attempts"] += 1
        try:
            r = requests.post(url, headers=headers, json=params, timeout=timeout)
        except Exception as exc:                                    # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(3 * out["attempts"])
            continue
        if r.status_code == 400:
            # The endpoint names the offending parameter; drop it and try once more.
            body = r.text[:500]
            dropped = next((k for k in list(params) if k not in ("model", "messages") and k in body), None)
            last = f"HTTP 400: {body}"
            if dropped:
                params.pop(dropped, None)
                out["params_dropped"].append(dropped)
                out["params_sent"] = sorted(k for k in params if k != "messages")
                continue
            break
        if r.status_code in (408, 429) or r.status_code >= 500:
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            time.sleep(5 * out["attempts"])
            continue
        if r.status_code != 200:
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            break
        try:
            body = r.json()
            result = (body["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:                                    # noqa: BLE001
            last = f"unreadable response: {type(exc).__name__}: {exc}"[:300]
            break
        out["raw_model_reply"] = result[:400]
        out["usage"] = body.get("usage")
        # polish_answer.py L57-68, verbatim.
        match = re.search(r"<Answer>([A-D])[^<]*<Answer>", result)
        if match:
            out["final_answer"] = f"<Answer>{match.group(1)}<Answer>"
            out["extractor_path"] = "upstream:tagged"
        else:
            match = re.search(r"\b([A-D])\b", result)
            if match:
                out["final_answer"] = f"<Answer>{match.group(1)}<Answer>"
                out["extractor_path"] = "upstream:bare-letter"
            else:
                # Upstream prints a warning and returns the reply unchanged. That is also what
                # carries an E/F answer through: upstream's two regexes are [A-D], the official
                # extractor's are [A-F], so `<Answer>E<Answer>` passes through here and is read by
                # branch 2 downstream. 33 of the 248 questions have more than four choices.
                out["final_answer"] = result
                out["extractor_path"] = "upstream:passthrough(unparsed reply)"
        out["elapsed_s"] = round(time.time() - t0, 2)
        out["error"] = None
        return out
    out["error"] = last
    out["final_answer"] = _fallback(answer)
    out["extractor_path"] = "upstream:exception-fallback"
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--only", default=None, help="comma-separated instance indices")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("EARTHBENCH_POLISH_TIMEOUT", "180")))
    ap.add_argument("--tries", type=int, default=int(os.environ.get("EARTHBENCH_POLISH_TRIES", "3")))
    ap.add_argument("--out", type=Path, default=None, help="summary json (default: <records>/_polish_summary.json)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="leave rows that already carry an error-free polish.json alone, so a "
                         "resumed run pays only for the rows it adds")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    key = os.environ.get("OPENAI_API_KEY") or ""
    if not a.dry_run and not (a.base_url and key):
        print("earthbench_polish: OPENAI_BASE_URL and OPENAI_API_KEY are required",
              file=sys.stderr)
        return 2
    if a.only:
        idx = [int(x) for x in a.only.split(",")]
    else:
        idx = sorted(int(p.name) for p in a.records.iterdir()
                     if p.is_dir() and p.name.isdigit() and (p / "record.json").is_file())

    rows, n_b2, n_called, n_skipped = [], 0, 0, 0
    for i in idx:
        rp = a.records / str(i) / "record.json"
        pp = a.records / str(i) / "polish.json"
        if a.skip_existing and pp.is_file():
            try:
                prev = json.loads(pp.read_text(encoding="utf-8"))
            except Exception:                                   # noqa: BLE001
                prev = None
            if prev and not prev.get("error"):
                n_skipped += 1
                n_b2 += bool(prev.get("branch2_without_polish"))
                rows.append(prev)
                print(f"  [{i:3d}] {prev.get('question_id')} already extracted -- skipped", flush=True)
                continue
        if not rp.is_file():
            print(f"  [{i:3d}] no record.json -- nothing to extract from", flush=True)
            rows.append({"instance": i, "error": "no record.json"})
            continue
        rec = json.loads(rp.read_text(encoding="utf-8"))
        raw = rec.get("final_answer")
        question = rec.get("query") or ""
        branch, would_extract = official_branch(raw)
        n_b2 += branch == "2:<Answer>X<Answer>"
        row = {"instance": i, "question_id": rec.get("question_id"), "subset": rec.get("subset"),
               "original_answer": raw, "upstream_source": UPSTREAM_SOURCE,
               "branch_without_polish": branch,
               "branch2_without_polish": branch == "2:<Answer>X<Answer>",
               "extracted_without_polish": would_extract,
               "polish_model": a.model, "ruling": "this step runs on the small model"}
        if raw is None or not str(raw).strip():
            # Nothing to extract from: upstream would have nothing to send either.
            row.update(final_answer=None, called=False, error="record has no final_answer",
                       extractor_path="not-called")
        elif not question:
            # polish_answer.py L169-171: no question found -> keep the answer, make no call.
            row.update(final_answer=raw, called=False, extractor_path="upstream:no-question(kept)",
                       error=None)
        elif a.dry_run:
            prompt = build_prompt(question, raw)
            row.update(final_answer=None, called=False, dry_run=True,
                       prompt_chars=len(prompt),
                       params_sent=sorted(k for k in _base_params(a.model) if k != "messages"))
        else:
            n_called += 1
            row.update(called=True, **polish_one(question, str(raw), model=a.model,
                                                 base_url=a.base_url, api_key=key,
                                                 timeout=a.timeout, tries=a.tries))
        if not a.dry_run:
            (a.records / str(i) / "polish.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        rows.append(row)
        print(f"  [{i:3d}] {row.get('question_id')} without-polish={branch} "
              f"-> {str(row.get('final_answer'))[:24]!r}"
              + (f"  ERR: {str(row.get('error'))[:80]}" if row.get("error") else ""), flush=True)

    rescued = [r["instance"] for r in rows
               if not r.get("branch2_without_polish") and r.get("called")
               and _B2.search(str(r.get("final_answer") or ""))]
    summary = {"n": len(rows), "model": a.model, "dry_run": bool(a.dry_run),
               "endpoint": a.base_url, "calls": n_called, "skipped_already_extracted": n_skipped,
               "n_branch2_without_polish": n_b2,
               "n_needing_the_extractor": len(rows) - n_b2,
               "n_rescued_into_branch2_by_the_extractor": len(rescued),
               "rescued_instances": rescued,
               "errors": [r["instance"] for r in rows if r.get("error")],
               "upstream_source": UPSTREAM_SOURCE}
    if not a.dry_run:
        (a.out or (a.records / "_polish_summary.json")).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
