"""Materialize Biomni-Eval1 instances: one biomedical reasoning question per instance.

The answer format differs per task. Upstream's `_compute_reward` dispatches on task_name and every
branch compares differently: a bare letter for crispr_delivery, an upper-cased gene symbol for the
three gwas_causal_gene tasks, a case-sensitive rsID for gwas_variant_prioritization, an OMIM dict
for rare_disease_diagnosis, and for patient_gene_detection a JSON object `{"causal_gene": [...]}`
whose list is intersected with the gold. The gold for that last task is stored as a bare gene id,
so feeding the gold straight back scores 0 on all 50 of its instances (11.5% of the benchmark);
the instructions therefore state the required form for each task.

Nothing is staged. Each instance's question text is self-contained and the answers are short
strings, so there is no corpus. The instruction written here says that nothing is staged and that
there is no network; the paper's setting, the benchmark's official one, replaces that sentence by the
data lake and open web (tools/make_datalake_tasks.py). The gold parquet is public, so with an open
network the traces are screened for the answer key.

The format line of the two lab_bench tasks has two variants, chosen by the environment variable
BIOMNI_EVAL1_LABBENCH_FORMAT when an instance is materialized. The questions of these tasks state
their own answer form (a letter inside [ANSWER]...[/ANSWER] tags, which the evaluator removes).
  as_question  (default) the line only says that case is ignored.
  letter_only  the line reads "Answer with the LETTER of the correct choice, and nothing else. Case
               is ignored." This is the line in the prompts of the paper's Biomni-Eval1 row.
Nothing else differs between the two.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, TASKS, load_instance, materialize_sources, rows


TASK_SIGNATURE = {
    "name": "answer_biomedical_reasoning_question",
    "description": (
        "Answer one biomedical reasoning question. The answer is compared to the reference by "
        "Biomni's own scorer (biomni/eval/biomni_eval1.py::_compute_reward), which compares "
        "differently for each task, so return the answer in the exact shape the task asks for "
        "via FINAL(answer=..., rationale=...). Only `answer` is scored."
    ),
    "spec": {"output": [
        {"name": "answer", "type": "str",
         "description": "The answer in this task's required format. See the instructions."},
        {"name": "rationale", "type": "str",
         "description": "How the answer was reached. Recorded, not scored."},
    ]},
}

# Each string states the shape `_compute_reward` compares for that task, read off the shipped
# scorer. The comparison notes say what is and is not normalised, so an answer is not lost to a
# detail the agent had no way to know.
_FORMAT = {
    "crispr_delivery":
        "Answer with a SINGLE LETTER (a-f) naming the delivery method, and nothing else. "
        "Case is ignored.",
    "gwas_causal_gene_gwas_catalog":
        "Answer with the GENE SYMBOL only (for example TP53), and nothing else. "
        "Case is ignored; surrounding whitespace is stripped.",
    "gwas_causal_gene_opentargets":
        "Answer with the GENE SYMBOL only (for example TP53), and nothing else. "
        "Case is ignored; surrounding whitespace is stripped.",
    "gwas_causal_gene_pharmaprojects":
        "Answer with the GENE SYMBOL only (for example TP53), and nothing else. "
        "Case is ignored; surrounding whitespace is stripped.",
    "gwas_variant_prioritization":
        "Answer with the VARIANT ID only (for example rs4253311), and nothing else. "
        "This comparison is CASE-SENSITIVE; only surrounding whitespace is stripped.",
    "lab_bench_dbqa":
        "Case is ignored.",
    "lab_bench_seqqa":
        "Case is ignored.",
    "patient_gene_detection":
        'Answer with a JSON object of the form {"causal_gene": ["ENSG00000141510"]} -- the key '
        'must be exactly "causal_gene" and its value a JSON list of Ensembl gene ids. The list '
        "is scored by intersection with the reference, so it is correct if it contains a "
        "reference gene. A bare gene id, not wrapped in this object, scores zero.",
    "rare_disease_diagnosis":
        'Answer with a JSON object carrying the OMIM id, of the form {"OMIM_ID": "154700"}. '
        "The id is compared exactly.",
    "screen_gene_retrieval":
        "Answer with the GENE SYMBOL only, and nothing else. Case is ignored.",
}
assert set(_FORMAT) == set(TASKS), sorted(set(TASKS) ^ set(_FORMAT))

# BIOMNI_EVAL1_LABBENCH_FORMAT; the first is the default and equals the entries of _FORMAT.
_LABBENCH_TASKS = ("lab_bench_dbqa", "lab_bench_seqqa")
LABBENCH_FORMATS = {
    "as_question": "Case is ignored.",
    "letter_only": "Answer with the LETTER of the correct choice, and nothing else. Case is ignored.",
}
assert all(_FORMAT[t] == LABBENCH_FORMATS["as_question"] for t in _LABBENCH_TASKS)

_PREAMBLE = (
    "Answer the biomedical question below. Work it out from the question itself: no data files "
    "are staged in this container and there is no network.\n\n"
    "Your answer is compared to a reference by the benchmark's own scorer, which compares a "
    "different way for each task. Return ONLY the answer in the required form -- no prose, no "
    "units, no explanation around it. Put any reasoning in `rationale`, which is recorded and "
    "not scored.\n\n"
)

VARIABLE_CONFIGS = [
    {"name": "question", "type": "str", "var_file": "inputs.py",
     "description": "The question to answer."},
    {"name": "task_name", "type": "str", "var_file": "inputs.py",
     "description": "Which of the benchmark's tasks this instance belongs to."},
    {"name": "instructions", "type": "str", "var_file": "inputs.py",
     "description": "What to do and the exact answer format the scorer accepts."},
]


def _labbench_format() -> str:
    variant = os.environ.get("BIOMNI_EVAL1_LABBENCH_FORMAT", "").strip() or "as_question"
    if variant not in LABBENCH_FORMATS:
        raise ValueError(f"BIOMNI_EVAL1_LABBENCH_FORMAT must be one of {sorted(LABBENCH_FORMATS)}, "
                         f"not {variant!r}")
    return LABBENCH_FORMATS[variant]


def _instructions(task_name: str) -> str:
    labbench = _labbench_format()      # read for every task, so that a wrong value fails every instance
    fmt = labbench if task_name in _LABBENCH_TASKS else _FORMAT[task_name]
    return _PREAMBLE + "REQUIRED ANSWER FORMAT FOR THIS TASK:\n" + fmt


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _variable_module(instance: dict) -> str:
    ir = instance["instance_result"]
    return (
        "# Generated by biomni_eval1/generator.py -- do not edit.\n"
        f"question = {instance['prompt']!r}\n"
        f"task_name = {ir['task_name']!r}\n"
        f"instructions = {_instructions(ir['task_name'])!r}\n"
    )


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "variables").mkdir(parents=True, exist_ok=True)
    (root / "task_signatures").mkdir(parents=True, exist_ok=True)
    materialize_sources()

    instance = load_instance(index, DEFAULT_SPLIT)
    inst_dir = root / "variables" / f"instance_{index}"
    if inst_dir.exists():
        shutil.rmtree(inst_dir)
    inst_dir.mkdir(parents=True, exist_ok=True)

    (inst_dir / "inputs.py").write_text(_variable_module(instance), encoding="utf-8")
    _write_json(inst_dir / "variable_configs.json", VARIABLE_CONFIGS)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


def stratification() -> dict:
    out: dict[str, int] = {}
    for r in rows():
        out[str(r["task_name"])] = out.get(str(r["task_name"]), 0) + 1
    return {"task_name": out}


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
