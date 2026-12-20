"""Materializes OOLONG instances: one variable module, its declaration and the gold record per index."""
from __future__ import annotations

import json
import pprint
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "answer_aggregate_question_over_long_context",
    "description": (
        "Answer one aggregate-reasoning question about a very long context. The question asks for a "
        "distributional property of the whole context -- a most/least frequent label, a count, a "
        "relative-frequency comparison, a user, or a date -- so every item has to be accounted for, "
        "not just located. Return the answer via FINAL(answer=...) in the exact format the question "
        "requests."
    ),
    "spec": {"output": [
        {"name": "answer", "type": "str",
         "description": (
             "The final answer in the form the question asks for, e.g. 'Label: human being' or "
             "'Answer: 42'. The official scorer takes the text after the last colon, so do not add "
             "trailing commentary after the answer."
         )},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# How the context reaches the agent. OOLONG's design puts it in the prompt; `_context_delivery`
# below explains the second mode.
#
# Neither instruction says HOW to work through the data. That is deliberate: with the context in
# the prompt and tools still available, what the coding agent does with it -- read it in context,
# or write it back out to a file and count with a script -- is the behaviour being measured, and an
# instruction that recommended either would produce it. What both instructions do say is how the
# answer is scored, which is not strategy: the official parser takes the text after the final
# colon, and numeric answers get partial credit that decays with the error, so refusing scores
# worse than estimating.

_INSTRUCTIONS_IN_PROMPT = (
    # "included in this prompt", not "above" or "below": this block always renders first, and
    # the sections after it are ordered by run_policy's prompt_order. A direction word here
    # would be a second place that has to be kept in step with that ordering.
    "Answer the question about the data included in this prompt. It is an aggregation question: it "
    "asks about the distribution over the WHOLE of that data, so every record has to be "
    "accounted for, not just the ones that are easy to find. Answer in exactly the format the "
    "question specifies. The official scorer parses the text after the final colon, so end with "
    "the answer and nothing after it. Numeric answers receive partial credit that decays with "
    "the size of the error, so give your best estimate rather than refusing."
)

_INSTRUCTIONS_STAGED_FILE = (
    "The data is at data/context.txt in your workspace -- it is large (roughly 600 KB), so read it "
    "programmatically rather than all at once. Answer the question about that data. It is an "
    "aggregation question: it asks about the distribution over the WHOLE file, so partial reading "
    "will not do; count or tally every record. Answer in exactly the format the question specifies. "
    "The official scorer parses the text after the final colon, so end with the answer and nothing "
    "after it. Numeric answers receive partial credit that decays with the size of the error, so "
    "give your best estimate rather than refusing."
)


def _context_delivery() -> str:
    """`in_prompt` (default) or `staged_file`, from run_policy.json beside this generator.

    OOLONG is a long-context benchmark and in-prompt delivery is its design; the paper's row uses
    it. The staged-file mode hands the context to the agent as a file instead. It measures a
    different thing: given a file, a coding agent greps and tallies it with a script, which says
    something about the agent and nothing about long-context reasoning. The mode is kept so that
    this contrast stays reproducible; its score is not an OOLONG score.
    """
    try:
        policy = json.loads((Path(__file__).resolve().parent / "run_policy.json").read_text())
    except Exception:
        return "in_prompt"
    mode = policy.get("context_delivery", "in_prompt")
    if mode not in ("in_prompt", "staged_file"):
        raise ValueError(
            f"run_policy.json context_delivery={mode!r}; expected 'in_prompt' or 'staged_file'")
    return mode


def _variable_module(instance: dict, delivery: str) -> str:
    """The question, and either the context itself or a pointer to it.

    A context of about 600 KB does not fit in one command-line argument (Linux caps a single
    argument at MAX_ARG_STRLEN = 131072 bytes), which is how Harbor's Codex adapter passes the
    prompt. The Harbor patch under compare/third_party/harbor sends an oversized prompt through
    stdin instead; `in_prompt` requires it.
    """
    lines = [
        f"instance_id = {instance['split'] + '_' + instance['condition'] + '_' + str(instance['global_index'])!r}",
        f"context_chars = {len(instance['context'])!r}",
    ]
    if delivery == "in_prompt":
        lines.append(f"context = {instance['context']!r}")
        lines.append(f"instructions = {_INSTRUCTIONS_IN_PROMPT!r}")
    else:
        lines.append("context_path = 'data/context.txt'")
        lines.append(f"instructions = {_INSTRUCTIONS_STAGED_FILE!r}")
    lines.append(f"question = {instance['question']!r}")
    return "\n".join(lines) + "\n"


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one benchmark instance's slice of a shared benchmark root."""
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    instance = load_instance(index, DEFAULT_SPLIT)
    delivery = _context_delivery()
    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance, delivery), encoding="utf-8")
    variable_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "context_chars", "type": "int",
         "description": "Size of the context in characters.", "var_file": module_name},
        {"name": "question", "type": "str",
         "description": "The aggregate question, including its required answer format.",
         "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.",
         "var_file": module_name},
    ]
    if delivery == "in_prompt":
        # No data/ directory at all. An empty workspace is the point: the context is in the
        # window and nowhere else, so anything the agent does with a file it had to put there
        # itself, which is exactly the behaviour being measured.
        variable_configs.insert(1, {
            "name": "context", "type": "str",
            "description": "The full long context, delivered in the prompt as OOLONG specifies.",
            "var_file": module_name})
    else:
        data_dir = inst_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "context.txt").write_text(instance["context"], encoding="utf-8")
        variable_configs.insert(1, {
            "name": "context_path", "type": "str",
            "description": "Workspace-relative path to the long context, staged on load.",
            "var_file": module_name})
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
