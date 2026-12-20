"""Emit SSTQA instances: one question, one workbook.

The table is handed over as .xlsx, not as text. SSTQA is about layout: hierarchical headers and
merged cells. Twenty of the 102 workbooks carry 259 merged ranges between them, and serialising a
merged range into a flat grid decides, on the agent's behalf, which cell a spanned header belongs
to. The workbook is therefore copied whole and the agent is given openpyxl to read it.

The corpus is small (102 workbooks, about 1 MB). Each instance stages exactly the one table its
question is about; staging all 102 would let an agent that cannot find its answer look in the
others.

Source root. The generator reads `test.jsonl` and `table/<table_id>.xlsx` from SSTQA_SOURCE_ROOT,
by default `$COMPARE_WORK/datasets/sstqa_zh`. For the paper's row this is the Chinese split, a
copy of `dataset/SSTQA-zh/` from github.com/zjukg/ASTRA at commit b12d12a5e9fe (see README.md).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from compare.paths import DATASETS
from dataset_adapter import LICENSE, N_QUESTIONS, N_TABLES, SOURCE_MIRROR, SOURCE_URL, SPLIT

# The folder that holds test.jsonl and table/. Point SSTQA_SOURCE_ROOT at a copy elsewhere.
SOURCE_ROOT = (os.environ.get("SSTQA_SOURCE_ROOT")
               or os.path.join(str(DATASETS), "sstqa_zh"))

# The task emitter builds instruction.md by concatenating the variables, `instructions` first, and
# appends its own answer-format block. Everything the agent needs to know about the table
# therefore travels as a variable.
INSTRUCTIONS = """\
You are given a semi-structured table and one question about it.

The table is at `data/table.xlsx`. It is a real spreadsheet, not a flattened grid: it has
hierarchical headers and merged cells, and the layout carries meaning. `openpyxl` is installed. A
merged range reports its value in the TOP-LEFT cell of the range and `None` in every other cell it
covers, so a bare row-by-row read will show blanks where a spanning header applies;
`worksheet.merged_cells.ranges` tells you where those ranges are.

Give the value the question asks for and nothing else -- no explanation, no restatement of the
question, no surrounding sentence. A unit is fine if the table gives one: the grader accepts a
value that is numerically correct but carries a differently-worded unit."""

# One .py file per variable, and the binding inside it is named after the file: the emitter
# executes the module and takes that name. A declaration without `var_file` is ignored.
VARIABLE_CONFIGS = [
    {"name": "instructions", "type": "str", "var_file": "instructions.py"},
    {"name": "query", "type": "str", "var_file": "query.py"},
]

# The materializer takes the task-signature file as the mark of a finished instance, and the
# emitter reads the names of the answer fields from it. The signature names one field, `answer`,
# which is what the emitter assumes when an instance has no signature, so an emitted task is the
# same with this file as without it.
TASK_SIGNATURE = {
    "name": "answer_table_question",
    "description": "Answer one question about a semi-structured table. Only `answer` is scored.",
    "spec": {"output": [
        {"name": "answer", "type": "str", "description": "The value the question asks for."},
    ]},
}


def _rows() -> list[dict[str, Any]]:
    p = Path(SOURCE_ROOT) / "test.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def generate(output_dir: str, n: int | None = None, **_: Any) -> dict[str, Any]:
    rows = _rows()
    if len(rows) != N_QUESTIONS:
        raise RuntimeError(f"expected {N_QUESTIONS} rows, source has {len(rows)}")
    if n is not None:
        rows = rows[:n]

    out = Path(output_dir)
    made = []
    for i, r in enumerate(rows):
        d = out / f"instance_{i}"
        (d / "data").mkdir(parents=True, exist_ok=True)
        src = Path(SOURCE_ROOT) / "table" / f"{r['table_id']}.xlsx"
        if not src.exists():
            raise RuntimeError(f"row {r['id']} names table {r['table_id']}, which is not in the corpus")
        shutil.copy(src, d / "data" / "table.xlsx")
        (d / "instructions.py").write_text("instructions = " + repr(INSTRUCTIONS) + "\n", encoding="utf-8")
        (d / "query.py").write_text("query = " + repr(str(r["query"])) + "\n", encoding="utf-8")
        (d / "variable_configs.json").write_text(
            json.dumps(VARIABLE_CONFIGS, ensure_ascii=False, indent=2), encoding="utf-8")
        (d / "instance_result.json").write_text(
            # `query` travels with the gold answer because ASTRA's judge prompts take the question
            # as an input; the benchmark's own prompt does not.
            json.dumps({"id": r["id"], "table_id": r["table_id"], "label": r["label"],
                        "query": r["query"]},
                       ensure_ascii=False), encoding="utf-8")
        made.append(d.name)

    return {"benchmark_id": "sstqa", "n_instances": len(made), "split": SPLIT,
            "source": SOURCE_URL, "mirror": SOURCE_MIRROR, "license": LICENSE,
            "n_tables": N_TABLES, "instances": made}


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize the instance of row `index` under `<benchmark_root>/variables/instance_<index>/`.

    This is the per-instance entry point the materializer calls. It writes, for one row, exactly
    the files that `generate()` writes for that row when its output folder is
    `<benchmark_root>/variables`.
    """
    rows = _rows()
    if len(rows) != N_QUESTIONS:
        raise RuntimeError(f"expected {N_QUESTIONS} rows, source has {len(rows)}")
    r = rows[index]

    root = Path(benchmark_root)
    d = root / "variables" / f"instance_{index}"
    (d / "data").mkdir(parents=True, exist_ok=True)
    src = Path(SOURCE_ROOT) / "table" / f"{r['table_id']}.xlsx"
    if not src.exists():
        raise RuntimeError(f"row {r['id']} names table {r['table_id']}, which is not in the corpus")
    shutil.copy(src, d / "data" / "table.xlsx")
    (d / "instructions.py").write_text("instructions = " + repr(INSTRUCTIONS) + "\n", encoding="utf-8")
    (d / "query.py").write_text("query = " + repr(str(r["query"])) + "\n", encoding="utf-8")
    (d / "variable_configs.json").write_text(
        json.dumps(VARIABLE_CONFIGS, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "instance_result.json").write_text(
        json.dumps({"id": r["id"], "table_id": r["table_id"], "label": r["label"],
                    "query": r["query"]},
                   ensure_ascii=False), encoding="utf-8")
    sig = root / "task_signatures" / f"task_signature_instance_{index}.json"
    sig.parent.mkdir(parents=True, exist_ok=True)
    sig.write_text(json.dumps(TASK_SIGNATURE, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    return root
