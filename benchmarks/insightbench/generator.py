"""Materialize one InsightBench instance: a real analysis goal plus the table(s), staged.

What the agent gets:
  goal        metadata["goal"] from flag-N.json, verbatim. The benchmark's own entry point
              (insightbench/main.py) never passes `goal` to agents.Agent, so it runs the paper's
              "w/ generic goal" condition. This build passes the real goal.
  table(s)    the instance's CSV at data/table.csv, plus data/user_table.csv for the nine
              instances that carry a "-sysuser" companion. Written under <instance>/data/, which
              the emitter copies to environment/data and delivers with `COPY data /workspace/data`.
  nothing else. The benchmark's agent is constructed with the table paths and the goal only; the
  metadata's `dataset_description`, `role` and `header` are withheld because they are not part
  of the official agent's input and because a header can name the subject of a gold insight.

The instruction has two variants, chosen by the environment variable INSIGHTBENCH_PROMPT when an
instance is materialized:
  official    (default) the task statement only: the role sentence, where the table is, the goal.
              This is the prompt of the paper's InsightBench row.
  with_hints  the same text followed by seven added sentences (compute the findings, one
              self-contained sentence per insight, no questions or plans, the insight budget, how
              scoring works, breadth without computation, an example of one insight). This is the
              instruction of the InsightBench ablation in the paper's appendix.
Nothing else differs between the two: the staged tables, the gold record, the answer format and
the task signature are the same files.

The output-format example is invented: it is about fictitious sales regions and shares no
vocabulary with any InsightBench gold.

The insight budget. The official metric is recall-only -- for each gold insight it takes the
best-matching prediction and averages, with no precision penalty and no cap on how many
predictions a system may submit. DataSTORM's released predictions have a median of 90 insights per
instance and the benchmark's own baseline exactly 12. The budget is fixed here at 90, and the
evaluator also reports the same run truncated to 12.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance

INSIGHT_BUDGET = 90            # keep in step with evaluator.DEFAULT_INSIGHT_BUDGET
PRIMARY_STAGED_NAME = "table.csv"
COMPANION_STAGED_NAME = "user_table.csv"
PROMPT_VARIANTS = ("official", "with_hints")     # INSIGHTBENCH_PROMPT; the first is the default


TASK_SIGNATURE = {
    "name": "generate_business_analytics_insights",
    "description": (
        "Analyze the supplied table(s) against a business analysis goal and return the "
        "findings. Return FINAL(insights=[...], summary=...): `insights` is a list of "
        "self-contained one-sentence findings, `summary` is a short report. The scored "
        "quantity is insight-level recall of a hidden set of gold insights, judged by an LLM."
    ),
    "spec": {"output": [
        {"name": "insights", "type": "list",
         "description": "Findings, one specific self-contained sentence each, most important "
                        "first."},
        {"name": "summary", "type": "str",
         "description": "A short written summary of what the analysis found."},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _prompt_variant() -> str:
    """The value of INSIGHTBENCH_PROMPT: `official` (default, the paper's row) or `with_hints`."""
    variant = os.environ.get("INSIGHTBENCH_PROMPT", "").strip() or PROMPT_VARIANTS[0]
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"INSIGHTBENCH_PROMPT={variant!r}: expected one of {PROMPT_VARIANTS}")
    return variant


def _instructions(has_companion: bool) -> str:
    tables = ("The data is at `data/table.csv` and `data/user_table.csv` (a companion table of "
              "users/employees that joins to the first). Both are already in the container."
              if has_companion else
              "The data is at `data/table.csv`, already in the container.")
    official = (
        "You are a data analyst. Investigate the table below against the analysis goal and "
        "report what you find.\n\n"
        f"{tables} Read it with python and pandas; there is NO network access, so do not try "
        "to install or download anything (pandas and numpy are already installed)."
    )
    if _prompt_variant() == "official":
        return official
    return (
        official + "\n\n"
        "Actually compute your findings from the data. Every insight must be a single "
        "self-contained sentence that a reader who has not seen the table could act on: name "
        "the column, the category, the direction, and the number where there is one. Do not "
        "write questions, plans, or descriptions of what you did.\n\n"
        f"Return up to {INSIGHT_BUDGET} insights, ordered most important first, and a short "
        "summary of the analysis. Scoring compares each of a hidden set of reference insights "
        "to whichever of your insights matches it best, so covering more distinct, specific "
        "findings helps and extra insights are not penalised. Breadth without computation does "
        "not: a vague sentence that could be true of any table matches nothing.\n\n"
        "Example of the shape of one insight (from an unrelated dataset): \"The West region "
        "accounts for 41% of orders, more than the other three regions combined.\""
    )


ANSWER_FORMAT = ('{"insights": ["<one specific finding per string>", "..."], '
                 '"summary": "<a short written report of the analysis>"}')


def _variable_module(instance: dict, has_companion: bool) -> str:
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"goal = {instance['goal']!r}",
        f"csv_path = {'data/' + PRIMARY_STAGED_NAME!r}",
    ]
    if has_companion:
        lines.append(f"user_csv_path = {'data/' + COMPANION_STAGED_NAME!r}")
    lines.append(f"instructions = {_instructions(has_companion)!r}")
    lines.append(f"answer_format = {ANSWER_FORMAT!r}")
    return "\n".join(lines) + "\n"


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one benchmark instance's slice of a shared benchmark root."""
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    instance = load_instance(index, DEFAULT_SPLIT)
    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)

    # Staged data. The table is the task; without it the prompt names a file the container does
    # not have. The emitter copies <instance>/data/ to environment/data and writes
    # `COPY data /workspace/data` into the Dockerfile.
    data_dir = inst_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tables = instance["tables"]
    shutil.copyfile(tables["primary"]["path"], data_dir / PRIMARY_STAGED_NAME)
    has_companion = tables["companion"] is not None
    if has_companion:
        shutil.copyfile(tables["companion"]["path"], data_dir / COMPANION_STAGED_NAME)

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance, has_companion),
                                        encoding="utf-8")
    variable_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "goal", "type": "str",
         "description": "The business analysis goal for this dataset.", "var_file": module_name},
        {"name": "csv_path", "type": "str",
         "description": "Path to the table to analyze, relative to the workspace.",
         "var_file": module_name},
    ]
    if has_companion:
        variable_configs.append(
            {"name": "user_csv_path", "type": "str",
             "description": "Path to the companion user table.", "var_file": module_name})
    variable_configs += [
        {"name": "instructions", "type": "str", "description": "What to produce.",
         "var_file": module_name},
        {"name": "answer_format", "type": "str", "description": "Shape of the answer.",
         "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)

    result = dict(instance["instance_result"])
    result["staged_tables"] = {
        "primary": {"staged_as": f"data/{PRIMARY_STAGED_NAME}",
                    "upstream_name": tables["primary"]["name"],
                    "size_bytes": tables["primary"]["size_bytes"]},
        "companion": ({"staged_as": f"data/{COMPANION_STAGED_NAME}",
                       "upstream_name": tables["companion"]["name"],
                       "size_bytes": tables["companion"]["size_bytes"]} if has_companion else None),
    }
    result["insight_budget"] = INSIGHT_BUDGET
    _write_json(inst_dir / "instance_result.json", result)
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json",
                TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
