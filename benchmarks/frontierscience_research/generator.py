"""Materializes one FrontierScience Research instance: the task statement as released, the
instruction text, the task signature, and the rubric as the grading record.

`generate_instance(index, benchmark_root)` writes
`<root>/variables/instance_<index>/{inputs.py, variable_configs.json, instance_result.json}` and
`<root>/task_signatures/task_signature_instance_<index>.json`. The rubric goes only into
`instance_result.json`, which the scorer reads; it is not part of the variables shown to the agent.
"""
from __future__ import annotations

import json
import pprint
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "solve_frontier_science_research_task",
    "description": (
        "Solve one PhD-level open-ended scientific research sub-task. The response is graded by an "
        "LLM judge against a 10-point rubric whose items cover the INTERMEDIATE reasoning steps -- "
        "definitions, derivations, and stated assumptions -- not only the final result, so the "
        "solution must show its work. Return it via FINAL(solution=...)."
    ),
    "spec": {"output": [
        {"name": "solution", "type": "str",
         "description": (
             "The complete worked solution: background theory used, definitions, the full "
             "derivation with intermediate expressions, and the final result. Credit is awarded "
             "per rubric item, so state each step explicitly rather than asserting the answer."
         )},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


_INSTRUCTIONS = (
    "Solve the research task above. Your response is graded by an LLM judge against a rubric of "
    "independently assessable items covering intermediate reasoning steps, so show the full "
    "derivation: state the background theory and definitions you rely on, carry the algebra "
    "explicitly, name your assumptions, and give the final result. Credit is per item, so a "
    "correct final answer with no derivation scores a small fraction of the available points."
)



def _variable_module(instance: dict) -> str:
    """The task statement, as released."""
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"subject = {instance['subject']!r}",
        f"problem = {instance['problem']!r}",
        f"instructions = {_INSTRUCTIONS!r}",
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
        {"name": "subject", "type": "str",
         "description": "physics, chemistry, or biology.", "var_file": module_name},
        {"name": "problem", "type": "str",
         "description": "The PhD-level research task statement, including its context section.",
         "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.",
         "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
