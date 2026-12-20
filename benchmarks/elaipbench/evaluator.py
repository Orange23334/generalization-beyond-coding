"""Grader for ELAIPBench: exact match after the benchmark runner's own answer parser.

Third-party origin: parse_answer, _parse_single_answer and _parse_multi_answer below are copied
verbatim from AgentSPEX, https://github.com/ScaleML/AgentSPEX at commit
b36677cee53eb5f2557f13bdf25dfb906b862fd1, file src/benchmarks/elaipbench/evaluate.py (a full
copy of that file is in _official_parser.py). License: Apache-2.0. Modified: the three functions
are unchanged; evaluate() and aggregate() below them are ours and replace the upstream
function of the same name, which reads result files of the AgentSPEX runner.

The parser is not widened. The consequence is measured: an answer that is only the bare gold
string scores 313/403 (SA-MCQ 0/88, MA-MCQ 313/315), because _parse_single_answer requires a
carrier phrase while _parse_multi_answer falls back to a bare run of letters. The task therefore
asks for the raw final-answer text in the official format, and this file parses it the way the
AgentSPEX runner does. Scoring a normalised letter field instead would change the task.

Denominator: an unparseable or missing answer is scored incorrect over all instances, and
`status` and `parsed_answer` are recorded so that aggregate() can also report the accuracy over
the parsed answers only, which is the upstream runner's convention (it averages over completed
questions). AgentSPEX's published 43.70 is not expressible as k/403 (176/403 = 43.67,
177/403 = 43.92), which is consistent with such a denominator.
"""
from __future__ import annotations
from typing import Any, Iterable, Mapping, Optional
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def parse_answer(response: str, question_type: str) -> Optional[str]:
    """Extract answer letter(s) from the agent's response.

    For SA-MCQ: returns a single letter like "B".
    For MA-MCQ: returns sorted letters like "ABC".
    """
    if question_type == "SA-MCQ":
        return _parse_single_answer(response)
    else:
        return _parse_multi_answer(response)


def _parse_single_answer(response: str) -> Optional[str]:
    """Extract a single answer letter (A/B/C/D) from the response."""
    valid = {"A", "B", "C", "D"}
    patterns = [
        r"answer is \((.)\)",
        r"Answer: \((.)\)",
        r"answer: \((.)\)",
        r"answer is ([A-D])\b",
        r"Answer: ([A-D])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, response)
        if match and match.group(1) in valid:
            return match.group(1)

    # Fallback: last standalone (X) pattern
    matches = re.findall(r"\(([A-D])\)", response)
    if matches:
        return matches[-1]

    return None


def _parse_multi_answer(response: str) -> Optional[str]:
    """Extract multiple answer letters from the response.

    Returns sorted letters as a string, e.g. "ABC".
    """
    valid = {"A", "B", "C", "D"}

    # Try: "The correct answers are (A, B, C)" or "(A, B, C)"
    match = re.search(r"answers? (?:are|is) \(([A-D](?:\s*,\s*[A-D])*)\)", response)
    if match:
        letters = set(re.findall(r"[A-D]", match.group(1)))
        if letters and letters <= valid:
            return "".join(sorted(letters))

    # Try: "answers are A, B, C" or "answers are A, B and C"
    match = re.search(r"answers? (?:are|is)\s+([A-D](?:\s*[,and]+\s*[A-D])*)", response)
    if match:
        letters = set(re.findall(r"[A-D]", match.group(1)))
        if letters and letters <= valid:
            return "".join(sorted(letters))

    # Try: "(A)(B)(C)" or "(A), (B), (C)"
    tail = response[-300:] if len(response) > 300 else response
    matches = re.findall(r"\(([A-D])\)", tail)
    if len(matches) >= 2:
        letters = set(matches)
        if letters <= valid:
            return "".join(sorted(letters))

    # Fallback: look for consecutive capital letters like "ABC" near end
    match = re.search(r"\b([A-D]{2,4})\b", tail)
    if match:
        letters = set(match.group(1))
        if letters <= valid:
            return "".join(sorted(letters))

    return None



SCORER_SOURCE = ("ScaleML/AgentSPEX @b36677cee53eb5f2557f13bdf25dfb906b862fd1 "
                 "src/benchmarks/elaipbench/evaluate.py::parse_answer, vendored verbatim")


def _raw(final_kwargs: Any) -> str:
    if isinstance(final_kwargs, Mapping):
        for k in ("final_answer", "answer_text", "response", "answer", "output"):
            if final_kwargs.get(k):
                return str(final_kwargs[k])
        return ""
    return str(final_kwargs or "")


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result or {}
    gold = str(ir.get("answer") or "").strip()
    qtype = str(ir.get("question_type") or "")
    raw = _raw(final_kwargs)
    parsed = parse_answer(raw, qtype) if raw else None
    status = "ok" if parsed else ("empty" if not raw.strip() else "unparseable")
    correct = bool(parsed) and parsed == gold
    return {"correct": correct, "score": 1.0 if correct else 0.0,
            "metrics": {"pattern": "official-parse-exact-match", "scorer_source": SCORER_SOURCE,
                        "question_type": qtype, "gold": gold, "parsed_answer": parsed,
                        "status": status, "paper_id": ir.get("paper_id"),
                        "instance_index": instance_index, "raw_len": len(raw)},
            "detail": (f"{qtype}: parsed {parsed!r} vs gold {gold!r} -> "
                       f"{'match' if correct else 'no match'} (status={status})")}


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    n = len(rows)
    hits = sum(1 for r in rows if r.get("correct"))
    completed = [r for r in rows if (r["metrics"] or {}).get("status") == "ok"]
    by_type: dict[str, list] = {}
    for r in rows:
        by_type.setdefault(str((r["metrics"] or {}).get("question_type") or "?"), []).append(r)
    per_type = {t: {"accuracy": round(100.0 * sum(1 for x in v if x.get("correct")) / len(v), 4),
                    "n": len(v)} for t, v in by_type.items() if v}
    full = 100.0 * hits / n if n else 0.0
    comp = (100.0 * sum(1 for r in completed if r.get("correct")) / len(completed)) if completed else 0.0
    return {"correct": False, "score": round(full, 4),
            "metrics": {"official_metric": "exact_match_pass@1_over_full_test_set",
                        "scorer_source": SCORER_SOURCE,
                        "accuracy_full_denominator": round(full, 4), "n_full": n,
                        "accuracy_completed_only": round(comp, 4), "n_completed": len(completed),
                        "per_question_type": per_type,
                        "n_unparseable": sum(1 for r in rows if (r["metrics"] or {}).get("status") == "unparseable"),
                        "n_empty": sum(1 for r in rows if (r["metrics"] or {}).get("status") == "empty")},
            "detail": (f"exact match {full:.2f} over all {n}; {comp:.2f} over the {len(completed)} "
                       f"that parsed (upstream's own denominator convention)")}
