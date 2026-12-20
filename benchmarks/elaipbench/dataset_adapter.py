"""Row loader for ELAIPBench: 403 questions over 137 AI research papers.

What the agent gets and what it does not. Each upstream row carries `paper_content` (the full
paper, median about 61k characters) and `relevant_passage` (the span of about 1.9k characters the
question was written from). The official AgentSPEX workflow passes `{{paper_content}}` and asks
the agent to "Locate the most relevant evidence in the paper": finding that span is part of the
task. So `paper_content` is exposed and `relevant_passage` is withheld.

The question type is exposed because the official prompts expose it: SA-MCQ says "only 1 correct
option", MA-MCQ says "2-3 correct options".

Source: huggingface.co/datasets/KangKang625/ELAIPBench (public, MIT License), file
elabench.jsonl, 403 rows, sha256 a92c7ad68c802e38... It holds SA-MCQ 88 and MA-MCQ 315 questions
over 137 distinct papers; every gold answer is alphabetically sorted over {A,B,C,D}. The file is
downloaded on first use into `$COMPARE_WORK/datasets/elaipbench/`.

Third-party origin: SA_MCQ_PROMPT and MA_MCQ_PROMPT below are quoted from AgentSPEX,
https://github.com/ScaleML/AgentSPEX at commit b36677cee53eb5f2557f13bdf25dfb906b862fd1, file
src/benchmarks/elaipbench/prompts.py. License: Apache-2.0. The strings are unmodified.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from compare.paths import DATASETS

DATASET_ID = "KangKang625/ELAIPBench"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
JSONL_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/elabench.jsonl"
DEFAULT_SPLIT = "test"
N_INSTANCES = 403

# Verbatim from ScaleML/AgentSPEX @b36677cee53eb5f2557f13bdf25dfb906b862fd1
# src/benchmarks/elaipbench/prompts.py. The run-together "only1" in SA_MCQ_PROMPT is upstream's
# (a line-continuation backslash) and is reproduced, not corrected: these strings set the answer
# format that the grader's regular expressions expect.
SA_MCQ_PROMPT = (
    "Please select the correct answer based on the paper content. Each question has only"
    "1 correct option.\n"
    'Format your final answer as: "The correct answer is (X)" where X is a single letter.'
)
MA_MCQ_PROMPT = (
    "Please select all correct answers based on the paper content. Each question has 2-3 "
    "correct options.\n\n"
    'Format your final answer as: "The correct answers are (X, Y, ...)" listing '
    'all correct letters in alphabetical order, e.g. "The correct answers are (A, B, C)".'
)

_CACHE: list[dict[str, Any]] | None = None


def _cache_path() -> Path:
    return DATASETS / "elaipbench" / "elabench.jsonl"


def _rows() -> list[dict[str, Any]]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    path = _cache_path()
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(JSONL_URL, timeout=600) as resp:
            path.write_bytes(resp.read())
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if len(rows) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} ELAIPBench rows, got {len(rows)}")
    _CACHE = rows
    return rows


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; ELAIPBench holds {N_INSTANCES} questions")
    row = _rows()[index]
    qtype = str(row["question_type"]).strip()
    if qtype not in ("SA-MCQ", "MA-MCQ"):
        raise RuntimeError(f"row {index}: unexpected question_type {qtype!r}")
    gold = str(row["answer"]).strip()
    if not gold or any(c not in "ABCD" for c in gold) or list(gold) != sorted(gold):
        raise RuntimeError(f"row {index}: gold {gold!r} is not a sorted subset of ABCD")
    instance = {
        "global_index": index,
        "split": split,
        "question_type": qtype,
        "question": str(row["question"]),
        "paper_content": str(row["paper_content"]),
        "answer_prompt": SA_MCQ_PROMPT if qtype == "SA-MCQ" else MA_MCQ_PROMPT,
        "instance_result": {
            "answer": gold,
            "question_type": qtype,
            "paper_id": row.get("paper_id"),
            "n_gold": len(gold),
            # relevant_passage is not carried: it is evidence for the gold answer, and finding it
            # is the task. It stays out of the instance entirely, not only out of the variables.
            "upstream": {"dataset": DATASET_ID, "index": index},
        },
    }
    json.dumps(instance, sort_keys=True, default=str)
    return instance
