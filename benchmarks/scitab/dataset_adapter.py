"""Deterministic loader for the public scientific table claim dataset."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any


BENCHMARK_ID = "scitab"
SPLIT = "test"
N_INSTANCES = 1224
SOURCE_COMMIT = "217cfbd71ebf39ba26a0938f0d87a9fce560e0fe"
SOURCE_URL = (
    "https://raw.githubusercontent.com/XinyuanLu00/SciTab/"
    f"{SOURCE_COMMIT}/dataset/sci_tab.json"
)

LABEL_TO_CODE = {
    "supports": "A",
    "refutes": "B",
    "not enough info": "C",
}

CODE_TO_LABEL = {value: key for key, value in LABEL_TO_CODE.items()}


def stable_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _download_json() -> list[dict[str, Any]]:
    request = urllib.request.Request(
        SOURCE_URL,
        headers={"User-Agent": "benchmark-generator/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read().decode("utf-8")
    parsed = json.loads(data)
    if not isinstance(parsed, list):
        raise ValueError("upstream data is not a JSON list")
    return parsed


def load_dataset(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load the pinned upstream JSON, caching only under ``cache_dir`` when set."""

    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "sci_tab.json"
        if cache_path.is_file():
            parsed = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                return parsed
            raise ValueError(f"cached data at {cache_path} is not a JSON list")

    parsed = _download_json()
    if cache_path is not None:
        tmp_path = cache_path.with_suffix(".json.tmp")
        tmp_path.write_text(stable_json(parsed), encoding="utf-8")
        tmp_path.replace(cache_path)
    return parsed


def load_row(index: int, cache_dir: Path | None = None) -> dict[str, Any]:
    data = load_dataset(cache_dir)
    if len(data) != N_INSTANCES:
        raise ValueError(f"expected {N_INSTANCES} rows, found {len(data)}")
    if index < 0 or index >= len(data):
        raise IndexError(f"index {index} out of range for {len(data)} rows")
    row = data[index]
    if not isinstance(row, dict):
        raise ValueError(f"row {index} is not a JSON object")
    return row


def sanitize_model_text(value: Any) -> Any:
    """Replace the benchmark's name and the words "benchmark"/"benchmarks" in model-facing text.

    The name becomes "this task" and the words become "evaluation set(s)", so the prompt does not
    name the benchmark it comes from.
    """

    if isinstance(value, str):
        value = re.sub(r"(?i)\bscitab\b", "this task", value)
        value = re.sub(r"(?i)\bsci\s+tab\b", "this task", value)
        value = re.sub(r"(?i)\bbenchmarks\b", "evaluation sets", value)
        value = re.sub(r"(?i)\bbenchmark\b", "evaluation set", value)
        return value
    if isinstance(value, list):
        return [sanitize_model_text(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_model_text(item) for item in value)
    if isinstance(value, dict):
        return {key: sanitize_model_text(item) for key, item in value.items()}
    return value


def table_markdown(row: dict[str, Any]) -> str:
    columns = [str(item) for item in sanitize_model_text(row["table_column_names"])]
    rows = [[str(cell) for cell in sanitize_model_text(raw_row)] for raw_row in row["table_content_values"]]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(cells) + " |" for cells in rows]
    return "\n".join([header, separator, *body])


def public_payload(row: dict[str, Any], index: int) -> dict[str, Any]:
    """Return prompt-safe fields only; no upstream ids, provenance, or answer."""

    return {
        "instance_id": f"{SPLIT}_{index}",
        "claim": sanitize_model_text(row["claim"]),
        "table_caption": sanitize_model_text(row["table_caption"]),
        "table_columns": sanitize_model_text(row["table_column_names"]),
        "table_rows": sanitize_model_text(row["table_content_values"]),
        "table_markdown": table_markdown(row),
        "label_options": {
            "A": "The claim is fully justified by the table.",
            "B": "The claim conflicts with the table.",
            "C": "The table does not provide enough information to decide the claim.",
        },
        "instructions": (
            "Classify the claim against the table. Choose exactly one option code "
            "from label_options, and base the choice only on the supplied table."
        ),
        "answer_format": "FINAL(answer=<one of 'A', 'B', or 'C'>, rationale=<brief evidence>)",
        "instance": {
            "row_index": index,
            "split": SPLIT,
            "table_shape": [len(row["table_content_values"]), len(row["table_column_names"])],
        },
    }


def instance_result(row: dict[str, Any], index: int) -> dict[str, Any]:
    label = str(row["label"])
    if label not in LABEL_TO_CODE:
        raise ValueError(f"unexpected label for row {index}: {label!r}")
    return {
        "answer": LABEL_TO_CODE[label],
        "label": label,
        "source_index": index,
        "source_id": row.get("id"),
        "source_table_id": row.get("table_id"),
        "source_paper_id": row.get("paper_id"),
    }
