"""Row loader for Test of Time, config `tot_semantic`, split `test` (2,800 rows).

Test of Time has two decoupled tasks and this build exposes one of them. The SOTA agent of the
paper's row (REMem-I) is scored on ToT-Semantic; ToT-Arithmetic (1,850 rows) and
ToT-Semantic-Large (46,480 rows) are different measures and are not part of this benchmark folder.

Each row's `prompt` field already contains the complete fact set for one synthetic temporal graph
plus the question and the official output instruction. It is passed through unchanged: the facts
are the search space (median 72 facts per prompt, maximum 1,803), and rewriting the prompt would
change what the published scores were measured on.

Source: huggingface.co/datasets/baharef/ToT at revision 736f32150f256cc8338562b189fa03e3396ab735,
file tot_semantic/test.json (CC BY 4.0). 8 question types x 350, 7 graph generators x 400,
5 fact orderings x 560. The file (about 29 MB) is downloaded on first use into
`$COMPARE_WORK/datasets/test_of_time/`.
"""
from __future__ import annotations
import json, urllib.request
from pathlib import Path
from typing import Any

from compare.paths import DATASETS

DATASET_ID = "baharef/ToT"
SOURCE_COMMIT = "736f32150f256cc8338562b189fa03e3396ab735"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET_ID}/tree/{SOURCE_COMMIT}"
JSON_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{SOURCE_COMMIT}/tot_semantic/test.json"
DEFAULT_SPLIT = "test"
N_INSTANCES = 2800
_CACHE = None

def _cache_path() -> Path:
    return DATASETS / "test_of_time" / "tot_semantic_test.json"

def _rows() -> list[dict[str, Any]]:
    global _CACHE
    if _CACHE is not None: return _CACHE
    p = _cache_path()
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(JSON_URL, timeout=600) as r: p.write_bytes(r.read())
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
    if len(rows) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} tot_semantic rows, got {len(rows)}")
    _CACHE = rows
    return rows

def n_instances(split: str = DEFAULT_SPLIT) -> int: return N_INSTANCES

def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; tot_semantic test holds {N_INSTANCES} rows")
    row = _rows()[index]
    inst = {
        "global_index": index, "split": split,
        "prompt": str(row["prompt"]),
        "question_type": str(row["question_type"]),
        "instance_result": {
            "answer": str(row["label"]),
            "label": str(row["label"]),
            "question_type": str(row["question_type"]),
            "graph_gen_algorithm": str(row.get("graph_gen_algorithm") or ""),
            "sorting_type": str(row.get("sorting_type") or ""),
            "upstream": {"dataset": DATASET_ID, "commit": SOURCE_COMMIT, "index": index},
        },
    }
    json.dumps(inst, sort_keys=True, default=str)
    return inst
