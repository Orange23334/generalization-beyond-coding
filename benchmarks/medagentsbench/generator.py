"""Materializes MedAgentsBench instances: the question, its options and the gold record."""
from __future__ import annotations

import json
import pprint
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "answer_multiple_choice_question",
    "description": (
        "Answer one multiple-choice question using the bound question and choices. "
        "Return the selected option letter via FINAL(answer=..., explanation=...)."
    ),
    "spec": {
        "output": [
            {
                "name": "answer",
                "type": "str",
                "description": "The selected option key, bare, exactly as it appears in choices.",
            },
            {
                "name": "explanation",
                "type": "str",
                "description": "Brief rationale for the selection.",
            },
        ]
    },
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _variable_module(instance: dict) -> str:
    """The question and its options, and nothing else.

    The row's subject / category / meta_info are not emitted: the official zero-shot prompt does
    not supply them, so they would be evidence the benchmark's own baselines never had.
    """
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"question = {instance['question']!r}",
        "choices = " + pprint.pformat(instance["options"], sort_dicts=True, width=100),
        "instructions = ('Choose exactly one option from choices. Answer with the bare option key "
        "(for example B) exactly as it appears in choices -- the official scorer compares keys by "
        "exact equality, so any other wording scores zero.')",
    ]
    return "\n".join(lines) + "\n"


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one benchmark instance's slice of a shared benchmark root."""
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    instance = load_instance(index, DEFAULT_SPLIT)
    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance), encoding="utf-8")
    variable_configs = [
        {
            "name": "instance_id",
            "type": "str",
            "description": "Stable generic instance identifier.",
            "var_file": module_name,
        },
        {
            "name": "question",
            "type": "str",
            "description": "Question text to answer.",
            "var_file": module_name,
        },
        {
            "name": "choices",
            "type": "dict",
            "description": "Mapping from option letters to option text.",
            "var_file": module_name,
        },
        {
            "name": "instructions",
            "type": "str",
            "description": "Generic response constraints.",
            "var_file": module_name,
        },
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
