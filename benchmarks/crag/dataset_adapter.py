"""Row loader for CRAG, restricted to the evaluation set that CacheRAG scored.

What this set is, and what it is not
------------------------------------
CRAG (Comprehensive RAG Benchmark, Meta; the dataset behind the KDD Cup 2024 challenge) holds
4,409 QA pairs, of which 2,706 were released: 1,371 validation (split 0) and 1,335 public test
(split 1). CRAG's own paper directs offline users to "use the validation set for development,
fine-tuning, and validation, and the public test set for testing and result reporting", so the
official offline denominator is 1,335.

The purpose-built agent paired with this benchmark, CacheRAG (arXiv:2604.26176), scored 578 of
them: the KG-answerable questions of the public test split. docs/dataset.md at the pinned commit
states the rule: "All questions with popularity labels non-empty are Knowledge Graph (KG)
questions". The filter is therefore

    split == 1  AND  popularity in {"head", "torso", "tail"}   ->  187 + 203 + 188 = 578

and it reproduces CacheRAG's own three files id for id (symmetric difference 0 against its
head/torso/tail-test.jsonl). 578 / 1,335 = 43.3% of the official public test set. This is not
"CRAG Task 2": it is Task 2 with the web half removed, a variant that exists in no official CRAG
task.

The set is regenerated from the official release and not taken from CacheRAG's copies, because
those copies dropped the `alt_ans` field and 33 of the 578 have a non-empty `alt_ans` ("Other
valid gold standard answers to the question"), which the official grader's own docstring requires
("Note each query can have multiple ground truth answers").

Version 5, never version 4. docs/dataset.md still links crag_task_1_and_2_dev_v4.jsonl.bz2, whose
schema has no `popularity` field. `popularity` is the only thing that identifies the
KG-answerable questions, so the documented link cannot build this set. The pinned file below is
v5 and its digest is checked on download.

The KG evidence
---------------
The task is KG question answering with no web input, so the questions are unanswerable without a
knowledge source, and the official mock KG is 4.58 GB across 19 git-LFS files: it cannot be
copied into 578 task images. What is staged instead is the KG evidence that CacheRAG's own
pipeline assembled for each question: `kg_response_str` from CacheRAG's released
results/kg_preprocessed.json, which its inference loop reads as `kb_content`, caps at 128*1000*4
characters, and passes to its answer generator as the sole retrieved content. The same cap is
applied here. The agent therefore sees exactly the KG records that CacheRAG's answer generator
saw, no more, while CacheRAG keeps everything that belongs to its own method (its plan cache, its
chain of thought, its state across questions). 19 of the 578 have empty KG evidence; those are
staged as an empty file, as CacheRAG saw them (its prompt substitutes the literal string 'EMPTY'
in that case).

Fetching
--------
Both sources are fetched from pinned public revisions into `compare.paths.DATASETS / "crag"` the
first time an instance is materialized, and every download is checked against a recorded SHA-256
before it is used. Nothing here reaches the network once the cache is populated.
"""
from __future__ import annotations

import bz2
import hashlib
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

# --- the benchmark -------------------------------------------------------------------------
BENCH_REPO = "facebookresearch/CRAG"
BENCH_COMMIT = "ad1518887dd4d9ebcd7de95388c7a62751e7705c"
BENCH_URL = f"https://github.com/{BENCH_REPO}/tree/{BENCH_COMMIT}"
DATA_NAME = "crag_task_1_and_2_dev_v5.jsonl.bz2"
DATA_URL = (f"https://media.githubusercontent.com/media/{BENCH_REPO}/{BENCH_COMMIT}/"
            f"data/{DATA_NAME}")
DATA_SHA256 = "d4c14897d8ea2f450a24e098b595d8247c6575f996f9869d6f27a020fe020618"
DATA_BYTES = 739310088

# --- CacheRAG's released KG evidence -------------------------------------------------------
CMP_REPO = "ysunbp/CacheRAG-code"
CMP_COMMIT = "db58ba5f5cfdde70ea64080f0a5fc3020d48449e"
CMP_BUNDLE_NAME = "CacheRAG-20260705T031737Z-3-001.zip"
CMP_BUNDLE_URL = (f"https://media.githubusercontent.com/media/{CMP_REPO}/{CMP_COMMIT}/"
                  f"{CMP_BUNDLE_NAME}")
CMP_BUNDLE_SHA256 = "664ddea129620698c79d51daf0473eb315b68fa5fac233d8dce26daffdbc3ddc"
CMP_KG_MEMBER = "CacheRAG/results/kg_preprocessed.json"
CMP_KG_NAME = "kg_preprocessed.json"
CMP_KG_SHA256 = "4a0790d7c56cc1e2cf3756385647fa70665bff62c99389c7c1dcd122dae10519"

# CacheRAG's own cap, scripts/crag-cacherag-deepseek-exp.py:
#     if len(retrieved_content) > 128*1000*4: retrieved_content = retrieved_content[:128*1000*4]
KG_CONTEXT_CHAR_CAP = 128 * 1000 * 4

ARMS = ("head", "torso", "tail")
ARM_SIZES = {"head": 187, "torso": 203, "tail": 188}
N_INSTANCES = 578
DEFAULT_SPLIT = "public_test_kg"
DERIVED_NAME = "crag_kg_public_test_578.json"

_ROWS: list[dict[str, Any]] | None = None
_KG: dict[str, str] | None = None


def _cache_dir() -> Path:
    from compare.paths import DATASETS
    return DATASETS / "crag"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path, sha256: str) -> Path:
    """Download once, to a .part file, and only promote it if the digest matches.

    Called when instances are materialized. An instance load with the cache already populated
    never reaches the network.
    """
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=1800) as r, open(part, "wb") as fh:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            fh.write(chunk)
    got = _sha256(part)
    if got != sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"digest mismatch for {url}: expected {sha256}, got {got}")
    os.replace(part, dest)
    return dest


def _build_eval_set() -> list[dict[str, Any]]:
    """Stream the pinned release and keep the KG-answerable public-test rows.

    `search_results` (the web half, five to fifty scraped pages per row and the reason the file
    is 739 MB compressed) is dropped: this is the KG-only variant, and CacheRAG's evaluation
    supplied no web content to any system it compared.
    """
    src = _fetch(DATA_URL, _cache_dir() / DATA_NAME, DATA_SHA256)
    keep = ("interaction_id", "query", "answer", "alt_ans", "query_time", "domain",
            "question_type", "static_or_dynamic", "split", "popularity")
    pop = re.compile(r'"popularity"\s*:\s*"(head|torso|tail)"')
    spl = re.compile(r'"split"\s*:\s*1\b')
    rows, seen = [], 0
    with bz2.open(src, "rt", encoding="utf-8") as fh:
        for line in fh:
            seen += 1
            if not pop.search(line) or not spl.search(line):
                continue
            obj = json.loads(line)
            if obj.get("split") == 1 and obj.get("popularity") in ARMS:
                rows.append({k: obj.get(k) for k in keep})
    if seen != 2706:
        raise RuntimeError(f"expected 2706 released CRAG records, streamed {seen}")
    if len(rows) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} KG public-test rows, got {len(rows)}")
    counts = {a: sum(1 for r in rows if r["popularity"] == a) for a in ARMS}
    if counts != ARM_SIZES:
        raise RuntimeError(f"arm sizes {counts} do not match CacheRAG's {ARM_SIZES}")
    # Deterministic order: the three popularity tiers in CacheRAG's own order, then by
    # interaction_id inside each. Grouping by tier is deliberate: any prefix of the instance list
    # drops an entire tier, which the emitter refuses, instead of emitting an unbalanced slice.
    rows.sort(key=lambda r: (ARMS.index(r["popularity"]), r["interaction_id"]))
    return rows


def _rows() -> list[dict[str, Any]]:
    global _ROWS
    if _ROWS is not None:
        return _ROWS
    derived = _cache_dir() / DERIVED_NAME
    if derived.is_file():
        rows = json.loads(derived.read_text(encoding="utf-8"))
        if len(rows) != N_INSTANCES:
            raise RuntimeError(f"cached eval set holds {len(rows)} rows, expected {N_INSTANCES}")
    else:
        rows = _build_eval_set()
        derived.parent.mkdir(parents=True, exist_ok=True)
        tmp = derived.with_suffix(".json.part")
        tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, derived)
    _ROWS = rows
    return rows


def _kg_contexts() -> dict[str, str]:
    """interaction_id -> the KG evidence that CacheRAG's answer generator was given."""
    global _KG
    if _KG is not None:
        return _KG
    path = _cache_dir() / CMP_KG_NAME
    if not path.is_file():
        bundle = _fetch(CMP_BUNDLE_URL, _cache_dir() / CMP_BUNDLE_NAME, CMP_BUNDLE_SHA256)
        with zipfile.ZipFile(bundle) as z, z.open(CMP_KG_MEMBER) as src:
            tmp = path.with_suffix(".json.part")
            with open(tmp, "wb") as dst:
                while True:
                    chunk = src.read(1 << 22)
                    if not chunk:
                        break
                    dst.write(chunk)
        os.replace(tmp, path)
    got = _sha256(path)
    if got != CMP_KG_SHA256:
        raise RuntimeError(f"digest mismatch for {CMP_KG_NAME}: expected {CMP_KG_SHA256}, got {got}")
    entries = json.loads(path.read_text(encoding="utf-8"))
    _KG = {e["interaction_id"]: (e.get("kg_response_str") or "") for e in entries}
    return _KG


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def arm_of(index: int) -> str:
    return _rows()[index]["popularity"]


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; this set holds {N_INSTANCES} questions")
    row = _rows()[index]
    iid = row["interaction_id"]
    kg = _kg_contexts().get(iid)
    if kg is None:
        raise RuntimeError(f"no KG evidence for interaction_id {iid}; CacheRAG's "
                           f"kg_preprocessed.json covers all {N_INSTANCES} and this one is absent")
    if len(kg) > KG_CONTEXT_CHAR_CAP:
        kg = kg[:KG_CONTEXT_CHAR_CAP]
    ground_truth = str(row["answer"])
    alt = [str(a) for a in (row.get("alt_ans") or []) if str(a).strip()]
    inst = {
        "global_index": index,
        "split": split,
        "question": row["query"],
        "query_time": row["query_time"],
        "kg_context": kg,
        "instance_result": {
            "interaction_id": iid,
            "question": row["query"],
            # `answer` is the field the emitter's oracle reads, and it is also the primary gold.
            "answer": ground_truth,
            "ground_truth": ground_truth,
            "alt_ans": alt,
            "ground_truths": [ground_truth] + alt,
            "query_time": row["query_time"],
            # Stratum keys. The emitter refuses a prefix that would drop a whole stratum, which
            # is why both of these are recorded: `subset` carries the popularity tier that
            # CacheRAG reported separate results on, `domain` carries the five CRAG domains.
            "subset": row["popularity"],
            "domain": row["domain"],
            "popularity": row["popularity"],
            "question_type": row["question_type"],
            "static_or_dynamic": row["static_or_dynamic"],
            "official_split": "public_test",
            "kg_context_chars": len(kg),
            "upstream": {
                "benchmark_repo": BENCH_REPO,
                "benchmark_commit": BENCH_COMMIT,
                "data_file": DATA_NAME,
                "data_sha256": DATA_SHA256,
                "selection": "split == 1 and popularity in {head, torso, tail}",
                "kg_evidence": (f"{CMP_REPO}@{CMP_COMMIT} {CMP_BUNDLE_NAME}:{CMP_KG_MEMBER} "
                                f"kg_response_str, capped at {KG_CONTEXT_CHAR_CAP} chars"),
            },
        },
    }
    json.dumps(inst, sort_keys=True, default=str)
    return inst
