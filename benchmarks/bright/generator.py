"""Materializes BRIGHT instances: the query, a pointer to the domain's corpus, and the gold record.

The corpus of a domain is written once under <benchmark_root>/corpus/ and every instance of that
domain links to it as data/corpus.jsonl; the emitter copies it into the task as a real file.
"""
from __future__ import annotations

import json
import pprint
import shutil
from pathlib import Path

from dataset_adapter import DEFAULT_SPLIT, load_instance


TASK_SIGNATURE = {
    "name": "retrieve_documents_for_reasoning_intensive_query",
    "description": (
        "Find the documents in a corpus that a reasoning-intensive query needs. Matching is not "
        "lexical: the query states a problem, and a relevant document is one whose content supports "
        "solving it, so keyword overlap with the query is a weak signal. The corpus is staged in the "
        "workspace as a JSONL file of {id, content} records. Return the TEN most relevant document "
        "ids in rank order, best first, via FINAL(ranked_ids=[...]). Scored by nDCG@10, so the "
        "ordering matters and returning fewer than ten only forfeits credit."
    ),
    "spec": {"output": [
        {"name": "ranked_ids", "type": "list",
         "description": (
             "Exactly ten document ids from the corpus, most relevant first. Use the `id` field "
             "verbatim (they look like 'topic_name/Article_0_12.txt'); ids not present in the "
             "corpus score nothing."
         )},
    ]},
}

def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


_INSTRUCTIONS = (
    "Find the documents this query needs and return the ten best in rank order. The corpus is at "
    "data/corpus.jsonl in your workspace: one JSON object per line with an `id` and a `content` "
    "field. It is large (50,000 to 121,000 documents), so read it programmatically rather than "
    "whole -- stream it, grep it, or index it. Relevance here is reasoning-based, not lexical: the "
    "documents that help are usually the ones stating the underlying principle or method, and they "
    "often share few words with the query, so searching the query's own terms tends to surface the "
    "wrong things. Return exactly ten ids, most relevant first, in FINAL(ranked_ids=[...])."
)



def _variable_module(instance: dict) -> str:
    """The query and the pointer to the corpus. The corpus itself never enters this module."""
    domain = instance["domain"]
    lines = [
        f"instance_id = {instance['split'] + '_' + domain + '_' + str(instance['global_index'])!r}",
        f"query = {instance['query']!r}",
        "corpus_path = 'data/corpus.jsonl'",
        f"n_documents = {instance['n_docs']!r}",
        f"instructions = {_INSTRUCTIONS!r}",
    ]
    return "\n".join(lines) + "\n"



def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one benchmark instance's slice of a shared benchmark root."""
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    instance = load_instance(index, DEFAULT_SPLIT)

    # One corpus per domain, written once. Four files for 423 instances.
    corpus_dir = root / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    dst = corpus_dir / f"{instance['domain']}.jsonl"
    if not dst.exists():
        shutil.copyfile(Path(instance["corpus_file"]), dst)

    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)
    # Expose the shared corpus to the instance as data/corpus.jsonl. A symlink, not a copy: every
    # query in a domain reads the same file, so 423 real copies would be about 13 GB on disk. The
    # emitter dereferences the link when it stages, so the container still receives a real file.
    data_dir = inst_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    link = data_dir / "corpus.jsonl"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(Path("..") / ".." / ".." / "corpus" / f"{instance['domain']}.jsonl")
    inst_dir.mkdir(parents=True, exist_ok=True)

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance), encoding="utf-8")
    variable_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "query", "type": "str",
         "description": "The reasoning-intensive information need.", "var_file": module_name},
        {"name": "corpus_path", "type": "str",
         "description": "Workspace-relative JSONL corpus of {id, content} records, staged on load.",
         "var_file": module_name},
        {"name": "n_documents", "type": "int",
         "description": "How many documents the corpus holds.", "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.", "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
