"""Row loader for MedAgentsBench, the paper's own `test_hard` split.

The split matters: MedAgentsBench exists because the easy split does not separate systems (its
paper contrasts GPT-4o at 88.2% on Full-MedQA with 32.2% on Hard-MedQA). Only `test_hard` is
exposed here.

Nine subsets, in the order the paper's Table 4 averages them, 862 rows:

    MedQA 100 | PubMedQA 100 | MedMCQA 100 | MedBullets 89 | MMLU 73
    MMLU-Pro 100 | MedExQA 100 | MedXpertQA-R 100 | MedXpertQA-U 100

`afrimedqa` (32) and `medqa_5options` (357) ship in the same repository and are not part of the
nine-subset headline; including them would change the macro average.

Source: github.com/gersteinlab/MedicalAgentsBench, pinned to commit
79dfe97784f0e8e127703d6317ad5c0974e05f97, files `data/<subset>/test_hard.jsonl`, fetched as plain
JSONL and cached under `$COMPARE_WORK/datasets/medagentsbench/` (or the folder named by
MEDAGENTSBENCH_CACHE).
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = "gersteinlab/MedicalAgentsBench"
SOURCE_COMMIT = "79dfe97784f0e8e127703d6317ad5c0974e05f97"
SOURCE_URL = f"https://github.com/{REPO}/tree/{SOURCE_COMMIT}/data"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{SOURCE_COMMIT}/data"
DEFAULT_SPLIT = "test_hard"


@dataclass(frozen=True)
class ConfigInfo:
    name: str          # display name, as the paper prints it
    path: str          # directory under data/
    count: int


# Order is the paper's; it fixes the global index space and therefore instance identity.
CONFIGS: tuple[ConfigInfo, ...] = (
    ConfigInfo("MedQA", "medqa", 100),
    ConfigInfo("PubMedQA", "pubmedqa", 100),
    ConfigInfo("MedMCQA", "medmcqa", 100),
    ConfigInfo("MedBullets", "medbullets", 89),
    ConfigInfo("MMLU", "mmlu", 73),
    ConfigInfo("MMLU-Pro", "mmlu-pro", 100),
    ConfigInfo("MedExQA", "medexqa", 100),
    ConfigInfo("MedXpertQA-R", "medxpertqa-r", 100),
    ConfigInfo("MedXpertQA-U", "medxpertqa-u", 100),
)

EXCLUDED = ("afrimedqa (32 rows)", "medqa_5options (357 rows)")

_CACHE: dict[str, list[dict[str, Any]]] = {}


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    if split != DEFAULT_SPLIT:
        raise ValueError(f"only {DEFAULT_SPLIT!r} is exposed; got {split!r}")
    return sum(cfg.count for cfg in CONFIGS)


def _cache_dir() -> Path:
    env = os.environ.get("MEDAGENTSBENCH_CACHE")
    if env:
        return Path(env)
    # Imported here so that the module itself loads where the `compare` package is not installed.
    from compare.paths import DATASETS
    return DATASETS / "medagentsbench"


def _rows(cfg: ConfigInfo) -> list[dict[str, Any]]:
    """The subset's rows, fetched once and cached on disk so materialization is reproducible."""
    if cfg.path in _CACHE:
        return _CACHE[cfg.path]
    cache = _cache_dir() / f"{cfg.path}__test_hard.jsonl"
    if cache.is_file():
        text = cache.read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(f"{BASE_URL}/{cfg.path}/test_hard.jsonl", timeout=90) as resp:
            text = resp.read().decode("utf-8")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text, encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(rows) != cfg.count:
        raise RuntimeError(f"{cfg.path}/test_hard.jsonl has {len(rows)} rows, expected {cfg.count}")
    _CACHE[cfg.path] = rows
    return rows


def _locate(index: int, split: str) -> tuple[ConfigInfo, int]:
    if index < 0:
        raise IndexError(f"index must be non-negative, got {index}")
    offset = index
    for cfg in CONFIGS:
        if offset < cfg.count:
            return cfg, offset
        offset -= cfg.count
    raise IndexError(f"index {index} out of range; {DEFAULT_SPLIT} holds {n_instances()} rows")


def _clean_options(options: Any) -> dict[str, str]:
    """Normalize only the TEXT of options the row already carries. Nothing is added or removed."""
    cleaned: dict[str, str] = {}
    if not isinstance(options, dict):
        return cleaned
    for key in sorted(options):
        value = options[key]
        if value is None:
            continue
        text = str(value).strip()
        if text:
            cleaned[str(key)] = text
    return cleaned


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    cfg, local_index = _locate(index, split)
    row = _rows(cfg)[local_index]
    options = _clean_options(row.get("options"))
    if not options:
        raise RuntimeError(f"{cfg.path}[{local_index}] carries no options")
    gold = str(row.get("answer_idx") or row.get("answer") or "").strip()
    if gold not in options:
        raise RuntimeError(f"{cfg.path}[{local_index}] gold {gold!r} is not an option key {sorted(options)}")
    instance = {
        "global_index": index,
        "local_index": local_index,
        "split": split,
        "question": str(row["question"]).strip(),
        "options": options,
        # No `public_meta`: the official zero-shot prompt supplies the question and the options and
        # nothing else, so the row's subject / category / meta_info are not passed on.
        "instance_result": {
            "answer": gold,
            "answer_idx": gold,
            "options": options,
            "dataset": cfg.name,
            "realidx": row.get("realidx"),
            "n_options": len(options),
            "upstream": {"config": cfg.path, "split": split, "index": local_index,
                         "commit": SOURCE_COMMIT},
        },
    }
    json.dumps(instance, sort_keys=True, default=str)
    return instance
