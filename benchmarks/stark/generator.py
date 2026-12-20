"""Materialize STaRK-PRIME instances.

One instance = one natural-language query over the PRIME semi-structured knowledge base, plus
the whole knowledge base. The agent returns a ranked list of node ids drawn from the full
129,375-node candidate pool; `evaluator.py` scores it with the benchmark's own
`stark_qa.evaluator.Evaluator`.

THE KNOWLEDGE BASE IS SHARED BETWEEN MATERIALIZED INSTANCES
-----------------------------------------------------------
`dataset_adapter.build_corpus()` writes one copy under `$COMPARE_WORK/datasets/stark/corpus/prime/`
and the data/ folder of each instance holds relative symlinks to it, so materializing the whole
split costs 17.5 MB, not 49 GB. The task emitter copies data/ with `symlinks=False`, which
dereferences the links: every emitted task gets a real copy (about 17 MB), which the task's
Dockerfile copies into the container.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dataset_adapter import (
    CORPUS_FILES,
    DEFAULT_DATASET,
    DEFAULT_SPLIT,
    TOP_K,
    build_corpus,
    corpus_dir,
    load_instance,
    n_instances,
)


TASK_SIGNATURE = {
    "name": "retrieve_from_semi_structured_knowledge_base",
    "description": (
        "Answer one STaRK-PRIME retrieval query. Return FINAL(ranked_ids=[...]): the node ids of "
        "the knowledge base staged with the task, most likely answer first. Any of the 129,375 "
        "nodes may be an answer and a query may have several. Only the first 100 ids are scored; "
        "the headline metric is Hit@1, with Hit@5, Recall@20 and MRR reported alongside."
    ),
    "spec": {"output": [
        {"name": "ranked_ids", "type": "list",
         "description": ("Ranked node ids as a JSON list of integers, best first, at most 100. "
                         "Every id must be an integer in range(129375).")},
    ]},
}


_INSTRUCTIONS = (
    "Retrieve from a semi-structured knowledge base. The knowledge base is the PRIME biomedical "
    "graph: 129,375 nodes with ids 0 to 129374, of ten types (disease, gene/protein, "
    "molecular_function, drug, pathway, anatomy, effect/phenotype, biological_process, "
    "cellular_component, exposure), joined by 4,050,249 typed relations. It is staged with the "
    "task in two xz-compressed files under /workspace/data, and there is NO network access, so "
    "everything you need is already on disk.\n\n"
    "  data/nodes.jsonl.xz  129,375 lines, one JSON object per node: "
    "{\"id\", \"type\", \"name\", \"source\", \"doc\"}. \"doc\" is the node's full text record.\n"
    "  data/edges.csv.xz    header src,dst,relation then 4,050,249 rows. Each row is one "
    "undirected relation between two node ids; the 18 relation names are ppi, carrier, enzyme, "
    "target, transporter, contraindication, indication, off-label use, synergistic interaction, "
    "associated with, parent-child, phenotype absent, phenotype present, side effect, interacts "
    "with, linked to, expression present, expression absent.\n\n"
    "Decompress with python's standard-library lzma module (for example "
    "`import lzma; lzma.open('data/nodes.jsonl.xz', 'rt')`) or with `xz -dk`. Uncompressed they "
    "are about 113 MB and 122 MB. python and numpy are installed; there is no embedding model, "
    "no vector index and no retrieval library, so build whatever index you need from these two "
    "files.\n\n"
    "Answer the question below by ranking node ids: the id you believe is the answer first, then "
    "the next most likely, and so on. Any of the 129,375 nodes may be the answer, some questions "
    "have several correct answers, and the answer is NOT restricted to a shortlist. Return at "
    f"most {TOP_K} ids -- ids after the first {TOP_K} are ignored. Rank order is what is scored: "
    "the headline metric is Hit@1, whether the FIRST id is a correct answer, and Hit@5, "
    "Recall@20 and MRR are reported alongside it."
)

_ANSWER_FORMAT = (
    f"A JSON list of at most {TOP_K} integers, each in range(129375), best first, "
    "for example [95886, 95887, 12].")


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _variable_module(instance: dict) -> str:
    lines = [
        f"instance_id = {instance['dataset'] + '_' + instance['split'] + '_' + str(instance['query_id'])!r}",
        f"question = {instance['question']!r}",
        f"instructions = {_INSTRUCTIONS!r}",
        f"nodes_path = {'data/' + CORPUS_FILES[0]!r}",
        f"edges_path = {'data/' + CORPUS_FILES[1]!r}",
        f"answer_format = {_ANSWER_FORMAT!r}",
    ]
    return "\n".join(lines) + "\n"


def _stage_corpus(inst_dir: Path, source: Path) -> None:
    """Relative symlinks into the one shared copy of the knowledge base.

    The task emitter copies this directory with `symlinks=False`, which dereferences them into
    real files inside the task, and its pointer check then verifies that `nodes_path` /
    `edges_path` resolve under environment/. A prompt that names a file the container will not
    have is refused there.
    """
    data_dir = inst_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in CORPUS_FILES:
        link = data_dir / name
        target = os.path.relpath(source / name, data_dir)
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(target, link)
        if not link.is_file():
            raise RuntimeError(f"staged corpus link {link} does not resolve to {source / name}")


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    source = build_corpus(DEFAULT_DATASET)
    instance = load_instance(index, DEFAULT_SPLIT, DEFAULT_DATASET)

    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)
    _stage_corpus(inst_dir, source)

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance), encoding="utf-8")
    variable_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "question", "type": "str",
         "description": "The natural-language retrieval query.", "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.",
         "var_file": module_name},
        {"name": "nodes_path", "type": "str",
         "description": "Staged node file, one JSON object per knowledge-base node.",
         "var_file": module_name},
        {"name": "edges_path", "type": "str",
         "description": "Staged relation file, one typed undirected edge per row.",
         "var_file": module_name},
        {"name": "answer_format", "type": "str", "description": "Shape of the answer.",
         "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json",
                TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    print(f"{n_instances()} instances available")
    generate_instance(0, "smoke_test")
