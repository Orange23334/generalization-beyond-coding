"""Row loader for the FrontierScience Research track: 60 PhD-level open-ended science tasks.

The source is OpenAI's release, huggingface.co/datasets/openai/frontierscience, file
research/test.jsonl at revision 25ed67db7da8f4591484e764008ff585544f5a30. Each row has four
fields: `problem` (the task), `answer` (the 10-point rubric, not a gold answer), `subject` and
`task_group_id`. The file holds 60 rows, 20 each in physics, chemistry and biology, and the
`Points:` entries of every rubric sum to 10.0.

There is no gold answer to withhold: the published rubric is the key. Grading is therefore an
LLM judge that reads the rubric, which is what the benchmark prescribes.

Rows scored by EoM are marked, not selected. EoM (github.com/zhentingqi/EoM), an earlier system
evaluated on this track, vendors the same data under
third_party/benchmarks/frontier-science-research/data/ and splits it into research_train.jsonl
(40 rows, used for its evolution) and research_test.jsonl (19 rows, used for its reported
accuracy). All 40 and all 19 problems appear in OpenAI's file, with no overlap, covering 59 of
the 60 rows. `in_comparator_test_split` marks the 19 and `comparator_trained_on` marks the 40, so
the evaluator can also report a number on EoM's own split.

The published file has 60 rows and 59 unique tasks. task_group_id
af50243e-3a60-4460-9536-f9a02c4f8eb8 appears twice, and the two rows are identical in `problem`
and `answer` after whitespace normalization. All 60 rows are kept, because dropping one would
shrink a published benchmark; `is_duplicate_row` marks the second occurrence so the evaluator
can report a deduplicated rate next to the as-published one.

Downloaded files are cached under `compare.paths.DATASETS / "frontierscience_research"`.
"""
from __future__ import annotations
import json, urllib.request
from pathlib import Path
from typing import Any

HF_REPO = "openai/frontierscience"
SOURCE_REVISION = "25ed67db7da8f4591484e764008ff585544f5a30"
RAW_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{SOURCE_REVISION}/research/test.jsonl"
COMPARATOR_REPO = "zhentingqi/EoM"
COMPARATOR_TEST_URL = f"https://raw.githubusercontent.com/{COMPARATOR_REPO}/main/third_party/benchmarks/frontier-science-research/data/research_test.jsonl"
COMPARATOR_TRAIN_URL = f"https://raw.githubusercontent.com/{COMPARATOR_REPO}/main/third_party/benchmarks/frontier-science-research/data/research_train.jsonl"
DEFAULT_SPLIT = "test"
N_INSTANCES = 60
RUBRIC_TOTAL = 10.0
_CACHE: list[dict[str, Any]] | None = None
_SPLITS: dict[str, set[str]] | None = None


def _cache_dir() -> Path:
    from compare.paths import DATASETS
    return DATASETS / "frontierscience_research"


def _fetch(url: str, name: str) -> bytes:
    p = _cache_dir() / name
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as r:
            p.write_bytes(r.read())
    return p.read_bytes()


def _jsonl(raw: bytes) -> list[dict[str, Any]]:
    # Split on b"\n", not with splitlines(): the problem and rubric strings carry LaTeX and
    # Unicode separators (U+2028 and similar) that str.splitlines treats as line breaks.
    out = []
    for chunk in raw.split(b"\n"):
        chunk = chunk.strip()
        if chunk:
            out.append(json.loads(chunk.decode("utf-8")))
    return out


def _norm(s: Any) -> str:
    # Full normalized text, never truncated: two of the 60 rows share their first 300 characters,
    # and a truncated key would mark both as part of EoM's split when only one is.
    return " ".join(str(s or "").split())


def _splits() -> dict[str, set[str]]:
    """EoM's own train/test partition, keyed by normalized problem text."""
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = {
            "comparator_test": {_norm(r.get("problem")) for r in _jsonl(_fetch(COMPARATOR_TEST_URL, "eom_research_test.jsonl"))},
            "comparator_train": {_norm(r.get("problem")) for r in _jsonl(_fetch(COMPARATOR_TRAIN_URL, "eom_research_train.jsonl"))},
        }
    return _SPLITS


def _rows() -> list[dict[str, Any]]:
    global _CACHE
    if _CACHE is None:
        rows = _jsonl(_fetch(RAW_URL, "research_test.jsonl"))
        if len(rows) != N_INSTANCES:
            raise RuntimeError(f"expected {N_INSTANCES} FrontierScience research rows, got {len(rows)}")
        _CACHE = rows
    return _CACHE


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; the research track holds {N_INSTANCES} tasks")
    row = _rows()[index]
    problem = str(row.get("problem") or "").strip()
    rubric = str(row.get("answer") or "").strip()
    if not problem or not rubric:
        raise RuntimeError(f"row {index} is missing its problem or its rubric")
    sp = _splits()
    k = _norm(problem)
    seen = [_norm(r.get("problem")) for r in _rows()[:index]]
    return {
        "global_index": index,
        "split": split,
        "problem": problem,
        "subject": str(row.get("subject") or ""),
        "instance_result": {
            "rubric": rubric,
            "problem": problem,
            "subject": str(row.get("subject") or ""),
            "task_group_id": row.get("task_group_id"),
            "rubric_total_points": RUBRIC_TOTAL,
            "is_duplicate_row": k in seen,
            "in_comparator_test_split": k in sp["comparator_test"],
            "comparator_trained_on": k in sp["comparator_train"],
            "upstream": {
                "hf_repo": HF_REPO, "revision": SOURCE_REVISION,
                "index": index, "file": "research/test.jsonl",
            },
        },
    }
