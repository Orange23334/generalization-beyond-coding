from __future__ import annotations

import json
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "answer_multihiertt_question",
    "description": (
        "Answer one question over a financial report made of several hierarchical tables and the "
        "paragraphs around them. Return FINAL(answer=...) with a single value: a number for a "
        "calculation, or the exact text span for a lookup. The answer alone is scored."
    ),
    "spec": {"output": [
        {"name": "answer", "type": "str",
         "description": "The final answer: one number, or one short text span copied from the document."},
    ]},
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# The output conventions below are the SOTA agent's own, quoted from its prompt suite
# (UBC-NLP/MoCA-Agent @f8004486749f7061e4f426320f71283e66a649a2 mocafin/prompts.py):
#   "The last line of code must print exactly one final value."
#   "for percentage-like questions, print the decimal fraction expected by FinQA-style
#    benchmarks. Do NOT multiply by 100."
#   "For yes/no questions, print only \"yes\" or \"no\". Never print Python booleans."
#   "Never print tuples, lists, or dictionaries."
#   "Do not round numerical answers aggressively; keep 4+ significant figures."
# Carrying the same conventions is what makes a score here readable against its published 71.17:
# an answer that is right but formatted under a different convention is scored wrong by both
# graders.
_INSTRUCTIONS = (
    "Answer the question using the financial report below. The report is several hierarchical "
    "tables plus the paragraphs around them; the answer usually needs one or two values read out "
    "of a table and then combined arithmetically, and sometimes values from the text as well.\n"
    "\n"
    "The same document is also staged as machine-readable JSON at `data/document.json` "
    "(keys: uid, question, paragraphs, tables as HTML strings, table_description as a "
    "cell-id -> sentence map). Read it with python if that is easier than reading the text below. "
    "Python 3 is available. There is no network access, so do not attempt to install anything or "
    "look anything up.\n"
    "\n"
    "Answer conventions, which the grader applies strictly:\n"
    "- Return exactly one value. Never a tuple, a list, a range, a sentence, or two candidates.\n"
    "- For a calculation, return the number only: digits, an optional leading minus sign, and an "
    "optional decimal point. No currency symbol, no percent sign, no thousands separators, no "
    "units, no words. Keep at least 4 significant figures; do not round aggressively.\n"
    "- Signs matter. A decrease, a loss or a net outflow is a negative number.\n"
    "- Keep the scale the table uses. If a table is stated in millions, answer in millions.\n"
    "- For a question about a percentage, a ratio, a rate or a portion, return the DECIMAL "
    "FRACTION, not the percentage-point form: 0.1234, not 12.34.\n"
    "- For a lookup question, return the exact span from the document -- a year, a label, a row "
    "name -- copied as it appears, with no extra words.\n"
    "- For a yes/no question, return exactly `yes` or `no`."
)

_ANSWER_FORMAT = (
    "a single value with nothing around it: a plain number (optional leading '-', optional "
    "decimal point, no symbols or separators) for a calculation, or the exact text span for a "
    "lookup"
)


def _variable_module(instance: dict) -> str:
    lines = [
        f"instance_id = {instance['split'] + '_' + str(instance['global_index'])!r}",
        f"question = {instance['question']!r}",
        f"document = {instance['document_text']!r}",
        "document_path = 'data/document.json'",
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

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance), encoding="utf-8")
    variable_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "question", "type": "str", "description": "The question to answer.",
         "var_file": module_name},
        {"name": "document", "type": "str",
         "description": "The financial report: paragraphs with each table spliced in at its marker.",
         "var_file": module_name},
        {"name": "document_path", "type": "str",
         "description": "The same report as JSON inside the task, for programmatic access.",
         "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.",
         "var_file": module_name},
        {"name": "answer_format", "type": "str", "description": "The shape of the final answer.",
         "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)

    # Staged data. The emitter copies <instance>/data/ to environment/data and writes
    # `COPY data /workspace/data` into the Dockerfile, which is the only thing that puts the file
    # inside the container -- environment/ is build context, not an upload, once a Dockerfile
    # exists. The document is gold-free: dataset_adapter._assert_gold_free() checked it before it
    # got here.
    data_dir = inst_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "document.json").write_text(
        json.dumps(instance["document"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
