from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dataset_adapter import get_instance


SPLIT = "validation"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def _py_json_assignments(assignments: dict[str, Any]) -> str:
    lines = ["from __future__ import annotations", "", "import json", ""]
    for name, value in assignments.items():
        payload = json.dumps(value, sort_keys=True, ensure_ascii=True)
        lines.append(f"{name} = json.loads({payload!r})")
    return "\n".join(lines) + "\n"


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one real public answer-bearing instance."""
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    row = get_instance(index, SPLIT)
    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)

    variables = {
        "instance_id": f"{SPLIT}_{index}",
        "question": row["question"],
        "tables": row.get("tables") or [],
        "topic": row.get("topic") or "",
        "instructions": (
            "Answer the quantitative finance question. The associated tables, if any, are "
            "markdown-formatted strings. Every answer in this benchmark is NUMERIC -- all 200 "
            "ground-truth values are floats -- so return a number, not a label or an option. "
            "The benchmark's headline setting is Program-of-Thought: write a Python function "
            "`def solution():` that computes the answer and returns it, run it, and report both "
            "the program and the number it returned."
        ),
        "answer_format": (
            "Return FINAL(python_solution=<the complete `def solution(): ... return answer` "
            "source>, answer=<the numeric value it returned, as a string>)."
        ),
    }
    module_name = "instance_variables.py"
    (inst_dir / module_name).write_text(_py_json_assignments(variables), encoding="utf-8")

    var_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable generic instance identifier.", "var_file": module_name},
        {"name": "question", "type": "str", "description": "Question text to answer.", "var_file": module_name},
        {"name": "tables", "type": "list[str]", "description": "Markdown-format tables associated with the question.", "var_file": module_name},
        {"name": "topic", "type": "str", "description": "Broad subject area for the question.", "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "General answer requirements.", "var_file": module_name},
        {"name": "answer_format", "type": "str", "description": "Required FINAL payload shape.", "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", var_configs)

    instance_result = {
        "answer": row["ground_truth"],
        "question_id": row.get("question_id"),
        "topic": row.get("topic"),
        "python_solution": row.get("python_solution", ""),
        "official_split": SPLIT,
    }
    _write_json(inst_dir / "instance_result.json", instance_result)

    task_signature = {
        "name": "answer_quantitative_question",
        "description": (
            "Answer one quantitative finance question using the bound question text and any "
            "markdown tables, in the benchmark's Program-of-Thought setting: write and run a "
            "`def solution():` function and report BOTH it and the number it returned, via "
            "FINAL(python_solution=..., answer=...). The official harness scores the number and "
            "separately reports an execution rate over the programs, so both are required."
        ),
        "spec": {
            "output": [
                {
                    "name": "python_solution",
                    "type": "str",
                    "description": "The complete `def solution(): ... return answer` source.",
                },
                {
                    "name": "answer",
                    "type": "str",
                    "description": "The numeric value the program returned, as a string.",
                },
            ]
        },
    }
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", task_signature)
    return root
