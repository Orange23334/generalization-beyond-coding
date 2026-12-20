"""Load MatSciBench's text-only split: 1,025 of 1,340 college-level materials science problems.

Why text-only. 315 of the 1,340 problems carry an image, and the benchmark reports those on a
separate multimodal axis. The SOTA agent's published number is on the text-only surface (the
"questions without images" of the benchmark's Table 3), so the runnable set here is the 1,025
problems whose `image` field is empty. This is a subset, not a re-cut: the official scoring
definition is unchanged and the split is the benchmark's own, drawn on the benchmark's own field.

Two question types, one scoring rule each. 956 are NUM and 69 are FORMULA. Upstream's
auto_judge.judge_single_response is explicit that "NUM final correctness always comes from the
rule judge" and that the LLM judge runs only for FORMULA questions and only when the
`--llm_judge` flag is passed. That flag is off by default and is left off here, so scoring is
fully deterministic on both types: no judge model, no judge cost, no judge variance.

The dataset repository declares no license.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Any

HF_REPO = "JunkaiZ/MatSciBench"
HF_REVISION = "a8ddd710ba59818709b20f0e9cfc984aaa7a7f81"
GH_REPO = "Jun-Kai-Zhang/MatSciBench"
GH_COMMIT = "042be2852ea6005a021d03f6501b0a56349bbda0"

HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"
SOURCE_URL = f"https://huggingface.co/datasets/{HF_REPO}/tree/{HF_REVISION}"
SCORER_SOURCE = (
    f"{GH_REPO} @{GH_COMMIT} evaluation/rule_judge.py::judge_num_answer and "
    "evaluation/grader.py::math_equal (numeric_equal, rel_tol=5e-2), vendored verbatim as "
    "_official_rule_judge.py and _official_grader.py; the LLM judge "
    "(auto_judge.judge_response_with_llm) is NOT used, matching upstream's default of "
    "--llm_judge off"
)

PARQUET = "MatSciBench.parquet"
PARQUET_SHA256 = "94b96f0a55b5d58a0f8a9c68799ded8f6627946239e805ac98e060c52399c1ed"
GRADER_SHA256 = "b2733f1cd5fb5cdb9d60b84bfa55372ffb5b38ffb11745a088b870d61e1dddae"
RULE_JUDGE_SHA256 = "fbadc8c49a9e2a3138ea73a2d30e4a1ec27f5cb2e4f19f0f37fdfe10fe7b6554"

DEFAULT_SPLIT = "test"
N_TOTAL = 1340
N_INSTANCES = 1025          # text-only
N_WITH_IMAGE = 315

_ROWS: list[dict[str, Any]] | None = None


def _cache_dir() -> Path:
    """The dataset cache: $COMPARE_WORK/datasets/matscibench.

    The environment variable MATSCIBENCH_CACHE stays as an override for a shared cache. The import
    of `compare.paths` is local because the evaluator imports this module inside every emitted
    task, where the `compare` package is absent and the cache is never read.
    """
    override = os.environ.get("MATSCIBENCH_CACHE")
    if override:
        return Path(override)
    from compare.paths import DATASETS
    return DATASETS / "matscibench"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def materialize_sources() -> dict[str, str]:
    cache = _cache_dir()
    pq = cache / "matscibench.parquet"
    if not (pq.exists() and pq.stat().st_size > 0):
        pq.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{HF_BASE}/{PARQUET}", pq)
    got = _sha256(pq)
    if got != PARQUET_SHA256:
        raise RuntimeError(f"{PARQUET} digest changed: expected {PARQUET_SHA256}, got {got}")
    here = Path(__file__).parent
    for name, want in (("_official_grader.py", GRADER_SHA256),
                       ("_official_rule_judge.py", RULE_JUDGE_SHA256)):
        g = _sha256(here / name)
        if g != want:
            raise RuntimeError(f"{name} digest changed: expected {want}, got {g}")
    return {PARQUET: PARQUET_SHA256, "_official_grader.py": GRADER_SHA256,
            "_official_rule_judge.py": RULE_JUDGE_SHA256,
            "hf_revision": HF_REVISION, "github_commit": GH_COMMIT}


def rows() -> list[dict[str, Any]]:
    """The text-only problems, ordered by qid so the source-textbook arms stay contiguous."""
    global _ROWS
    if _ROWS is None:
        import pandas as pd
        df = pd.read_parquet(_cache_dir() / "matscibench.parquet")
        df = df[df["image"].apply(lambda a: len(a) == 0)]
        df = df.sort_values("qid").reset_index(drop=True)
        _ROWS = df.to_dict("records")
    return _ROWS


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    del split
    return len(rows())


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    del split
    all_rows = rows()
    if not 0 <= index < len(all_rows):
        raise IndexError(f"instance {index} out of range (have {len(all_rows)})")
    r = all_rows[index]
    return {
        "question": str(r["question"]),
        "unit": str(r.get("unit") or ""),
        "n_answers": str(r.get("number_of_answers") or "single"),
        "instance_result": {
            "qid": str(r["qid"]),
            "type": str(r["type"]),
            "answer": str(r["answer"]),
            "unit": str(r.get("unit") or ""),
            "number_of_answers": str(r.get("number_of_answers") or "single"),
            "difficulty_level": str(r.get("difficulty_level") or ""),
            "primary_category": str(r.get("primary_category") or ""),
            "source": str(r.get("source") or ""),
            "instance_index": index,
        },
    }
