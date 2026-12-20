"""Materialize ELAIPBench instances.

`generate_instance(index, benchmark_root)` writes, for one question,

    <benchmark_root>/variables/instance_<index>/inputs.py              question type, question,
                                                                       full paper text, answer prompt
    <benchmark_root>/variables/instance_<index>/variable_configs.json
    <benchmark_root>/variables/instance_<index>/instance_result.json   the gold record
    <benchmark_root>/task_signatures/task_signature_instance_<index>.json

which is the layout the task emitter reads. The paper is part of the prompt; nothing is staged
as a file.
"""
from __future__ import annotations

import json
import pprint
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "answer_paper_question",
    "description": (
        "Answer one multiple-choice question about an AI research paper, using the full paper text "
        "supplied as a variable. Return your final answer VERBATIM in the format answer_prompt "
        "demands, via FINAL(final_answer=..., reasoning=...). The official grader parses the raw "
        "text with the benchmark runner's own regexes -- a bare letter does not parse for SA-MCQ."
    ),
    "spec": {"output": [
        {"name": "final_answer", "type": "str",
         "description": "The final answer sentence, exactly in the format answer_prompt specifies."},
        {"name": "reasoning", "type": "str",
         "description": "The evidence from the paper that supports it."},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _variable_module(instance: dict) -> str:
    """Question, full paper, and the official answer-format instruction.

    `relevant_passage` -- the span the question was written from -- is not here and is not in the
    instance at all. Locating it in the paper is the task.
    """
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"question_type = {instance['question_type']!r}",
        f"question = {instance['question']!r}",
        f"paper_content = {instance['paper_content']!r}",
        f"answer_prompt = {instance['answer_prompt']!r}",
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
        {"name": "question_type", "type": "str",
         "description": "SA-MCQ (one correct option) or MA-MCQ (two to three).", "var_file": module_name},
        {"name": "question", "type": "str", "description": "The question and its lettered options.",
         "var_file": module_name},
        {"name": "paper_content", "type": "str", "description": "The full text of the paper.",
         "var_file": module_name},
        {"name": "answer_prompt", "type": "str",
         "description": "The benchmark's own instruction, including the exact required answer format.",
         "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
