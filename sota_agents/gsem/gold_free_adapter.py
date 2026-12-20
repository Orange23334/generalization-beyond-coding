"""Gold-free view of the staged MedAgentsBench instances, for the sandboxed agent only.

prepare.sh copies this file as `<run>/bench/dataset_adapter.py` beside `instances.json`, and
gsem_run.py loads it when GSEM_ADAPTER_DIR names that folder. It serves exactly what the official
zero-shot prompt gives a model (question and options) plus dataset and realidx for the record.
`answer_idx` is absent, which is why the run log prints `gold=None`: the label is never in the
sandbox. Scoring happens on the host afterwards, with the benchmark's own adapter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_PAYLOAD = json.loads((_HERE / "instances.json").read_text(encoding="utf-8"))
_ROWS: dict[str, Any] = _PAYLOAD["instances"]
DEFAULT_SPLIT = "test_hard"


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    if split != DEFAULT_SPLIT:
        raise ValueError(f"only {DEFAULT_SPLIT!r} is exposed; got {split!r}")
    return int(_PAYLOAD["n_instances"])


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if split != DEFAULT_SPLIT:
        raise ValueError(f"only {DEFAULT_SPLIT!r} is exposed; got {split!r}")
    row = _ROWS.get(str(index))
    if row is None:
        raise IndexError(f"instance {index} was not staged for this run (staged: {_PAYLOAD['ids']})")
    options = dict(row["options"])
    return {
        "global_index": index,
        "split": split,
        "question": row["question"],
        "options": options,
        "instance_result": {
            "options": options,
            "dataset": row["dataset"],
            "realidx": row["realidx"],
            "n_options": len(options),
        },
    }
