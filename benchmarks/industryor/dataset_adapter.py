"""Row loader for IndustryOR: 100 real-world operations-research problems.

Two answer keys are carried, because the benchmark's answer key changed after ReLoop, the
purpose-built agent paired with it, was evaluated.

CardinalOperations/IndustryOR on Hugging Face has been edited. Commit b0081192 ("Upload
IndustryOR.json", 2026-05-03) rewrites ten of the 100 en_answer values relative to e1bb617
(2025-10-11); the 100 en_question strings are identical across both revisions, so this is a
re-solve of the answer key, not a change of task.

data/IndustryOR_fixedV2.jsonl of github.com/junbolian/ReLoop agrees with e1bb617 on 100/100
answers and with b0081192 on 90/100. "fixedV2" is therefore ReLoop's file name for the upstream
file of that time; ReLoop did not edit the answer key.

At the benchmark's own tolerance of 1e-6 all ten answers flip, so the choice is worth up to 10
points and is made explicitly:
  ground_truth          <- e1bb617 == ReLoop's file. Primary: the key that ReLoop's published
                           score was measured against.
  ground_truth_current  <- b0081192. Reported by aggregate() as a secondary accuracy.
The ten ids are 1, 7, 17, 22, 29, 40, 47, 85, 91, 98.

The file is one JSON object per line, but individual lines contain literal carriage returns inside
string values, so it must be read as bytes and split on b"\\n"; Python's universal-newline text mode
truncates row 1 at the first \\r.

Downloaded files are cached under `compare.paths.DATASETS / "industryor"`.
"""
from __future__ import annotations
import json, urllib.request
from pathlib import Path
from typing import Any

REPO = "junbolian/ReLoop"
SOURCE_COMMIT = "176a79072312db335aaab5169301d98d118a2380"
SOURCE_URL = f"https://github.com/{REPO}/blob/{SOURCE_COMMIT}/data/IndustryOR_fixedV2.jsonl"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{SOURCE_COMMIT}/data/IndustryOR_fixedV2.jsonl"
HF_REPO = "CardinalOperations/IndustryOR"
HF_COMPARATOR_REV = "e1bb61749274"      # 2025-10-11, the release ReLoop measured against
HF_CURRENT_REV = "b00811923f167cdf4ae1677c33cd61d4eea78f48"   # 2026-05-03, the later release
HF_CURRENT_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_CURRENT_REV}/IndustryOR.json"
DRIFTED_IDS = (1, 7, 17, 22, 29, 40, 47, 85, 91, 98)
DEFAULT_SPLIT = "test"
N_INSTANCES = 100
_CACHE = None
_CURRENT_CACHE = None

def _cache_path() -> Path:
    from compare.paths import DATASETS
    return DATASETS / "industryor" / "IndustryOR_fixedV2.jsonl"

def _rows() -> list[dict[str, Any]]:
    global _CACHE
    if _CACHE is not None: return _CACHE
    p = _cache_path()
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(RAW_URL, timeout=300) as r: p.write_bytes(r.read())
    # Each line is a JSON object followed by a trailing comma: the file is a JSON array's
    # elements written one per line with the enclosing brackets removed. Parsing it line by line
    # without stripping that comma fails with "Extra data" on every row that has one.
    raw = p.read_bytes()
    rows = []
    for chunk in raw.split(b"\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk.endswith(b","):
            chunk = chunk[:-1]
        rows.append(json.loads(chunk.decode("utf-8")))
    if len(rows) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} IndustryOR rows, got {len(rows)}")
    _CACHE = rows
    return rows

def _current_rows() -> list[dict[str, Any]]:
    """The benchmark's later Hugging Face release (pinned), for the secondary accuracy."""
    global _CURRENT_CACHE
    if _CURRENT_CACHE is not None:
        return _CURRENT_CACHE
    p = _cache_path().with_name("IndustryOR_hf_main.json")
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(HF_CURRENT_URL, timeout=300) as r:
            p.write_bytes(r.read())
    raw = p.read_bytes()
    try:
        rows = json.loads(raw.decode("utf-8"))          # this release is a pretty-printed array
    except json.JSONDecodeError:
        rows = []
        for chunk in raw.split(b"\n"):
            chunk = chunk.strip()
            if not chunk or chunk in (b"[", b"]"):
                continue
            if chunk.endswith(b","):
                chunk = chunk[:-1]
            rows.append(json.loads(chunk.decode("utf-8")))
    if len(rows) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} rows in the current release, got {len(rows)}")
    _CURRENT_CACHE = rows
    return rows


def n_instances(split: str = DEFAULT_SPLIT) -> int: return N_INSTANCES

def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; IndustryOR holds {N_INSTANCES} problems")
    row = _rows()[index]
    cur = _current_rows()[index]
    q = str(row.get("en_question") or row.get("question") or "")
    cur_q = str(cur.get("en_question") or cur.get("question") or "")
    if " ".join(q.split()) != " ".join(cur_q.split()):
        raise RuntimeError(
            f"row {index}: the question text differs between the release ReLoop used and the "
            f"current one. The two keys can only be compared while the task is the same.")
    ans = row.get("en_answer", row.get("answer"))

    def _f(v):
        try:
            return float(str(v).strip())
        except Exception:
            return None

    gt = _f(ans)
    gt_cur = _f(cur.get("en_answer", cur.get("answer")))
    inst = {
        "global_index": index, "split": split,
        "question": q,
        "instance_result": {
            "answer": ans, "ground_truth": gt,
            "ground_truth_current": gt_cur,
            "ground_truth_drifted": gt_cur is not None and gt is not None
                                    and abs(gt - gt_cur) > 1e-6 * max(abs(gt_cur), 1e-12),
            "problem_id": row.get("id", index + 1),
            "upstream": {
                "repo": REPO, "commit": SOURCE_COMMIT, "index": index,
                "answer_key": f"hf:{HF_REPO}@{HF_COMPARATOR_REV} (== ReLoop fixedV2)",
                "answer_key_current": f"hf:{HF_REPO}@{HF_CURRENT_REV[:12]}",
            },
        },
    }
    json.dumps(inst, sort_keys=True, default=str)
    return inst
