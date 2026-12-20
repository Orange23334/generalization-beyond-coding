"""Materialize Test of Time (ToT-Semantic) instances.

`generate_instance(index, benchmark_root)` writes, for one row of the test file,

    <benchmark_root>/variables/instance_<index>/inputs.py              instance_id and prompt
    <benchmark_root>/variables/instance_<index>/variable_configs.json
    <benchmark_root>/variables/instance_<index>/instance_result.json   the gold record
    <benchmark_root>/task_signatures/task_signature_instance_<index>.json

which is the layout the task emitter reads.
"""
from __future__ import annotations

import json
import pprint
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "answer_temporal_question",
    "description": (
        "Answer one temporal-reasoning question from the facts given in `prompt`. The prompt is the "
        "benchmark's own, verbatim, and already states the required output format: a JSON object "
        "with \"explanation\" and \"answer\". Return BOTH via FINAL(answer=..., explanation=...) "
        "-- every official prompt demands both, and the grader scores `answer` byte-for-byte."
    ),
    "spec": {"output": [
        {"name": "answer", "type": "str",
         "description": "The final answer value, exactly as the prompt specifies. Case-sensitive; no trailing punctuation."},
        {"name": "explanation", "type": "str",
         "description": "The reasoning, which every official prompt requires."},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _variable_module(instance: dict) -> str:
    """The benchmark's own prompt, unchanged, and nothing else.

    The prompt already carries the fact set, the question and the output-format instruction. It is
    not rewritten or split: the facts are the search space (median 72 per prompt, max 1,803) and
    the format instruction is what the grader's byte-for-byte match expects.
    `question_type` is not exposed: the official prompt never names it, and a solver told the type
    could pair it with a label prior to score 0.1446 without reading a single fact.
    """
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"prompt = {instance['prompt']!r}",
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
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "prompt", "type": "str",
         "description": "The benchmark's own prompt: the temporal facts, the question, and the required output format.",
         "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
