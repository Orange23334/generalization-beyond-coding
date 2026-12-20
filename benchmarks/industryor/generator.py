"""Materializes one IndustryOR instance: the problem statement as released, the instruction
text, the task signature, and both answer keys as the grading record.

`generate_instance(index, benchmark_root)` writes
`<root>/variables/instance_<index>/{inputs.py, variable_configs.json, instance_result.json}` and
`<root>/task_signatures/task_signature_instance_<index>.json`. The answer keys go only into
`instance_result.json`, which the scorer reads.
"""
from __future__ import annotations

import json
import pprint
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "solve_operations_research_problem",
    "description": (
        "Solve one real-world operations-research problem. The benchmark's own instruction is to "
        "'Build a mathematical model and corresponding python code', so return BOTH via "
        "FINAL(math_model=..., python_code=..., objective=...). Only the objective value is scored, "
        "at a relative tolerance of 1e-6, but the model and the program are what the task produces."
    ),
    "spec": {"output": [
        {"name": "math_model", "type": "str",
         "description": "The mathematical formulation: decision variables, objective, constraints."},
        {"name": "python_code", "type": "str",
         "description": "Runnable solver code that computes the optimum."},
        {"name": "objective", "type": "str",
         "description": "The optimal objective value as a number."},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


_INSTRUCTIONS = (
    "Solve this optimization problem. Formulate the mathematical model (sets, parameters, "
    "decision variables with their CONTINUOUS/INTEGER/BINARY domains, constraints, objective), "
    "then write and RUN python code that builds and solves it, and report the optimal objective "
    "value. Two solvers are already installed and need no licence key or network: `pulp` (bundles "
    "the CBC solver) and `gurobipy` (size-limited licence, ample for problems of this scale). "
    "There is no network access, so do not attempt to install anything. Report the objective value "
    "your program actually printed, not a hand-computed figure. It is checked against the reference "
    "at a relative tolerance of 1e-6, so report it at full precision."
)


def _variable_module(instance: dict) -> str:
    """The problem statement, as released."""
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"question = {instance['question']!r}",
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
        {"name": "question", "type": "str", "description": "The operations-research problem statement.",
         "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.", "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
