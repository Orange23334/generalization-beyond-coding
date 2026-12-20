"""Materializes one CRAG instance of the 578-question knowledge-graph set: the question, its
query time, the instruction text, and the knowledge-base content as a staged file.

`generate_instance(index, benchmark_root)` writes
`<root>/variables/instance_<index>/{inputs.py, variable_configs.json, instance_result.json,
data/kg_context.txt}` and `<root>/task_signatures/task_signature_instance_<index>.json`.
The gold answers go only into `instance_result.json`, which the scorer reads.
"""
from __future__ import annotations

import json
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "answer_crag_kg_question",
    "description": (
        "Answer one CRAG question from the knowledge-base content staged in the container. "
        "Return the answer via FINAL(answer=...). Keep it as short as possible; write exactly "
        "\"I don't know\" when the evidence does not settle it -- the official grader counts that "
        "as missing rather than incorrect, and an incorrect answer is penalised."
    ),
    "spec": {"output": [
        {"name": "answer", "type": "str",
         "description": "The answer, as short as possible, or exactly \"I don't know\"."},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


KG_CONTEXT_REL = "data/kg_context.txt"

# A transcription of CacheRAG's own answer prompt, so that neither agent is told more than the
# other. CacheRAG scripts/crag-cacherag-deepseek-exp.py::kb_qa, lines 267-273, is:
#   "Please provide a brief answer as short as possible to the question based on your own knowledge
#    and the following relevant CONTENT extracted from Knowledge Base. Here are some special notes:
#    1. If the query is asking about a latest game/final game of a certain team, you need to pay
#       attention to the query time and identify the latest game before the current query time,
#       instead of directly refer to the latest game shown in the retrieved content.
#    2. If the query is in movie domain, you need to notice that some of the content is indeed the
#       movie/person ID, instead of the quantity.
#    Answer "I don't know" if you are not confident of your answer. Please think step by step."
# Only the delivery changes: CacheRAG pastes the knowledge-base content into the prompt, and here
# the same content is a file in the container, because a single question can carry half a
# megabyte of it. Nothing is added about false-premise questions or about the grader's 75-token
# trim, because CacheRAG's prompt says nothing about either.
_INSTRUCTIONS = (
    "Answer the question below. Give a brief answer, as short as possible, based on your own "
    "knowledge and on the CONTENT extracted from a knowledge base that is staged in this "
    "container.\n\n"
    f"The knowledge-base content for this question is the file /workspace/{KG_CONTEXT_REL}. It can "
    "be large (up to about half a megabyte) and it can be empty; read it with shell tools or "
    "python rather than assuming its shape. There is no network access, so that file and your own "
    "knowledge are the only sources available.\n\n"
    "Here are some special notes:\n"
    "1. If the query is asking about a latest game or final game of a certain team, pay attention "
    "to the query time and identify the latest game before that query time, instead of directly "
    "referring to the latest game shown in the retrieved content.\n"
    "2. If the query is in the movie domain, notice that some of the content is a movie or person "
    "ID rather than a quantity.\n\n"
    "Answer \"I don't know\" if you are not confident of your answer. Think step by step."
)

_ANSWER_FORMAT = (
    "A brief answer, as short as possible -- the answer itself, not a sentence of explanation. "
    "Write exactly \"I don't know\" if you are not confident of your answer."
)


def _variable_module(instance: dict) -> str:
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"question = {instance['question']!r}",
        f"query_time = {instance['query_time']!r}",
        f"kg_context_file = {KG_CONTEXT_REL!r}",
        f"instructions = {_INSTRUCTIONS!r}",
        f"answer_format = {_ANSWER_FORMAT!r}",
    ]
    return "\n".join(lines) + "\n"


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one benchmark instance's slice of a shared benchmark root."""
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    instance = load_instance(index, DEFAULT_SPLIT)
    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)

    # The knowledge-base content, written where the emitter picks it up: <instance>/data/ is
    # copied to environment/data and a `COPY data /workspace/data` is generated for it. Staging is
    # not delivery: the delivery check of the harness proves that the file reaches the container.
    data_dir = inst_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "kg_context.txt").write_text(instance["kg_context"], encoding="utf-8")

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance), encoding="utf-8")
    variable_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "question", "type": "str", "description": "The CRAG question.",
         "var_file": module_name},
        {"name": "query_time", "type": "str",
         "description": "The time the question was asked; answers are relative to it.",
         "var_file": module_name},
        {"name": "kg_context_file", "type": "str",
         "description": "Path to the staged knowledge-base content for this question.",
         "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.",
         "var_file": module_name},
        {"name": "answer_format", "type": "str", "description": "The shape of the answer.",
         "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
