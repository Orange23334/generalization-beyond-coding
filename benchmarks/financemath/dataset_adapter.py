from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from typing import Any


DATA_URLS = {
    "validation": "https://raw.githubusercontent.com/yale-nlp/FinanceMath/main/data/validation.json",
}


@lru_cache(maxsize=None)
def load_split(split: str = "validation") -> list[dict[str, Any]]:
    if split not in DATA_URLS:
        raise ValueError(f"unsupported split {split!r}; public answers exist only for validation")
    with urllib.request.urlopen(DATA_URLS[split], timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"expected list for split {split!r}")
    return data


def get_instance(index: int, split: str = "validation") -> dict[str, Any]:
    data = load_split(split)
    if index < 0 or index >= len(data):
        raise IndexError(f"index {index} outside {split} split of size {len(data)}")
    row = dict(data[index])
    if row.get("ground_truth") is None:
        raise ValueError(f"row {index} in split {split!r} has no public ground truth")
    return row


def split_size(split: str = "validation") -> int:
    return len(load_split(split))
