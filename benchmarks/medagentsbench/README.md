# MedAgentsBench (`medagentsbench`)

## What it measures

MedAgentsBench tests medical reasoning on multiple-choice questions that current models find hard:
its `test_hard` split keeps, from eight medical question-answering datasets (nine subsets), the
questions that fewer than half of the tested models answer correctly. The agent reads a question and
its options and returns one option key.

A made-up illustration of a question: "A patient presents with symptom X after treatment Y. Which
of the following is the most likely cause? (A) ... (B) ... (C) ... (D) ..."

## Data

- Source: `gersteinlab/MedicalAgentsBench` on GitHub
  (https://github.com/gersteinlab/MedicalAgentsBench), commit
  `79dfe97784f0e8e127703d6317ad5c0974e05f97`, files `data/<subset>/test_hard.jsonl`. The same
  collection is on Hugging Face as `super-dainiu/MedicalAgentsBench`.
- License: MIT, as stated for the collection by its authors. The questions are taken from
  existing datasets (subsets MedQA, PubMedQA, MedMCQA, MedBullets, MMLU, MMLU-Pro, MedExQA,
  MedXpertQA-R, MedXpertQA-U); the terms of those datasets were not determined.
- The data is not part of this repository. On first use `dataset_adapter.py` downloads the nine
  files at the pinned commit into `$COMPARE_WORK/datasets/medagentsbench/` (about 1 MB;
  `MEDAGENTSBENCH_CACHE` overrides the folder). `generator_summary.json` lists their sha256. You
  download the data yourself under the terms above.

## Instances

The build holds the 862 questions of `test_hard` in the order of the benchmark paper's table:
MedQA 100, PubMedQA 100, MedMCQA 100, MedBullets 89, MMLU 73, MMLU-Pro 100, MedExQA 100,
MedXpertQA-R 100, MedXpertQA-U 100. Two further folders of the source (`afrimedqa`,
`medqa_5options`) are not part of the nine-subset benchmark and are not built. The paper's row
uses 432 of the 862 (two disjoint 25% samples drawn by subset).

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize medagentsbench --ids benchmarks/medagentsbench/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks medagentsbench --prompt-form v1` (the `emit_options` of that file).

## Metric and scorer

Accuracy by exact match on the option key. `_official_grader.py` is the benchmark's own scorer
(`output/utils.py`, MIT), unmodified; `evaluator.py` calls it for every answer. The comparison is
plain string equality with the gold key, so an answer that is not the bare key scores zero. No
judge model is involved. `aggregate()` reports the unweighted mean over the nine subsets (the
benchmark paper's headline) and the accuracy over instances.

A constant answer scores about 21% (`generator_summary.json`, `null_solver`).

## Network policy

`web_mode` is `none`: the coding agent reaches its model endpoint and nothing else, and its web
search tool is off.

## Resources a run needs

- Python package `numpy` (used by the upstream scorer).
- Nothing else: no staged files, index, database or GPU.

## SOTA agent

GSEM, https://github.com/unname797/gsem, commit `9feffd2ff590`. The recipe is in
`sota_agents/gsem/`. GSEM answers with the help of a memory graph built from past clinical cases,
which the coding agent does not have.

## Run

    python -m compare.harness.materialize medagentsbench --n 3
    python -m compare emit medagentsbench
    python -m compare run --tasks $COMPARE_WORK/tasks/medagentsbench --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and caches the nine subset files, loads one instance |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables and the gold record of one instance |
| `evaluator.py` | `evaluate()` for one answer, `aggregate()` for the benchmark score |
| `_official_grader.py` | the upstream scorer of `gersteinlab/MedicalAgentsBench`, with an origin header |
| `run_policy.json` | network mode, attempts, instance counts, the paired SOTA agent |
| `benchmark_spec.json` | identity and public resources of the benchmark |
| `generator_summary.json` | build facts, file digests, the no-work floor |
