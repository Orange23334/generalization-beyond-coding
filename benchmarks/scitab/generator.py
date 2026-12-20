"""Per-instance generator for scientific-table claim verification."""

from __future__ import annotations

import json
import pprint
from pathlib import Path
from typing import Any

from dataset_adapter import (
    N_INSTANCES,
    SPLIT,
    instance_result,
    load_row,
    public_payload,
    stable_json,
)


VARIABLE_CONFIGS: list[dict[str, str]] = [
    {
        "name": "instance_id",
        "var_file": "instance_id.py",
        "type": "str",
        "description": "Stable identifier for this instance.",
    },
    {
        "name": "claim",
        "var_file": "claim.py",
        "type": "str",
        "description": "Claim to classify against the supplied table.",
    },
    {
        "name": "table_caption",
        "var_file": "table_caption.py",
        "type": "str",
        "description": "Caption describing the supplied table.",
    },
    {
        "name": "table_markdown",
        "var_file": "table_markdown.py",
        "type": "str",
        "description": "Markdown rendering of the supplied table.",
    },
    {
        "name": "label_options",
        "var_file": "label_options.py",
        "type": "dict[str, str]",
        "description": "Allowed option codes and their meanings.",
    },
    {
        "name": "instructions",
        "var_file": "instructions.py",
        "type": "str",
        "description": "Generic instructions for producing the final classification.",
    },
    {
        "name": "answer_format",
        "var_file": "answer_format.py",
        "type": "str",
        "description": "Required FINAL payload shape.",
    },
    {
        "name": "instance",
        "var_file": "instance.py",
        "type": "dict",
        "description": "Structured public metadata without the answer.",
    },
]


TASK_SIGNATURE: dict[str, Any] = {
    "name": "classify_claim_from_table",
    "description": (
        "Classify the bound claim using the supplied table and caption. "
        "Return FINAL(answer=..., rationale=...), where answer is exactly "
        "one of the option codes A, B, or C and rationale is a brief "
        "evidence-based explanation."
    ),
    "spec": {
        "input": [
            {"name": item["name"], "type": item["type"], "description": item["description"]}
            for item in VARIABLE_CONFIGS
        ],
        "output": [
            {
                "name": "answer",
                "type": "str",
                "description": "One option code: A, B, or C.",
            },
            {
                "name": "rationale",
                "type": "str",
                "description": "Brief explanation grounded in the supplied table.",
            },
        ],
    },
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stable_json(payload), encoding="utf-8")


def _write_variable(path: Path, name: str, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = pprint.pformat(value, sort_dicts=True, width=100)
    path.write_text(f"{name} = {rendered}\n", encoding="utf-8")


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one instance under a shared benchmark root and return it."""

    idx = int(index)
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    row = load_row(idx, cache_dir=root / "_source_cache")
    public = public_payload(row, idx)

    var_dir = root / "variables" / f"instance_{idx}"
    var_dir.mkdir(parents=True, exist_ok=True)
    for config in VARIABLE_CONFIGS:
        _write_variable(var_dir / config["var_file"], config["name"], public[config["name"]])
    _write_json(var_dir / "variable_configs.json", VARIABLE_CONFIGS)
    _write_json(var_dir / "instance_result.json", instance_result(row, idx))

    sig_dir = root / "task_signatures"
    _write_json(sig_dir / f"task_signature_instance_{idx}.json", TASK_SIGNATURE)
    return root


__all__ = ["N_INSTANCES", "SPLIT", "generate_instance"]
