# MultiHiertt

MultiHiertt measures multi-step numerical reasoning over a financial report that consists of several
tables, most of them hierarchical, and the text around them. The answer to a question is a number
computed from values in the tables and the text, or a short text span copied from the report (a
made-up illustration: "What is the change in total revenue from 2017 to 2018, in millions?").

## Data

- Source: `yilunzhao/MultiHiertt` on Hugging Face
  (https://huggingface.co/datasets/yilunzhao/MultiHiertt), file `multihiertt_data/dev.json`, pinned to
  revision `f18473da528dede3d9ce2274366d9ee8102ea0fd` and checked against the md5
  `aa73b7ebb90f93de0f7ae13381055921` (36 MB).
- License: MIT, as stated by the dataset's authors.
- Split: the development split, 1,044 questions (842 arithmetic, 202 span selection). The answers of
  the test split are not public.
- The data is not part of this repository. `dataset_adapter.py` downloads the file on the first
  materialize call into `$COMPARE_WORK/datasets/multihiertt/`; you use it under the dataset's license.

## Instances in the paper

The row of the paper's results table compares the two agents on n = 261 questions: a seeded 25%
sample of the 1,044 development questions, stratified by the two question types.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize multihiertt --ids benchmarks/multihiertt/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks multihiertt --prompt-form v1` (the `emit_options` of that file).

## Metric and scorer

The headline metric is answer accuracy as the SOTA agent MoCA-Agent defines it: a numeric answer is
correct when it is within 1% (relative) of the reference, also after multiplying or dividing it by
100, and a text answer is correct on string equality after normalization. `evaluator.py` calls
MoCA-Agent's own `answers_match` for this (`_official_moca_executor.py`). As in the paper, a numeric
prediction whose magnitude matches a positive reference also counts as correct (the official
MultiHiertt scorer drops the sign of a prediction, while `answers_match` is sign-sensitive); the
evaluator applies this rule to every agent and records which of the two rules accepted an answer
(`answers_match`, `magnitude_match_positive_gold`). No judge model is involved.

The evaluator also reports the benchmark's own Exact Match and F1 by calling the official MultiHiertt
scorer (`_official_mh_*.py`) on every instance. Under the answer-only submission format used here
these two columns cannot exceed 90.61, because the official scorer drops the minus sign of a
predicted number; `generator_summary.json` lists this and the other limits of the scorers.

## Web access

`web_mode` is `none`. The coding agent's container reaches the model endpoint and nothing else, and
the model provider's built-in web search is switched off. The report is given in the prompt and is
also staged in the task as `data/document.json`.

## Resources

No index, database, service or GPU is needed. The scorer needs the Python packages `numpy`, `scipy`,
`six`, `sympy` and `tqdm`, which the emitted task image installs.

## SOTA agent

MoCA-Agent (MoCA* in the paper's table: the released code, which lacks one unreleased component),
https://github.com/UBC-NLP/MoCA-Agent, commit `f8004486749f`. The recipe that sets it up
and runs it on the shared backbone is in `sota_agents/moca_agent/`.

## Commands

    python -m compare.harness.materialize multihiertt --n 3
    python -m compare emit multihiertt
    python -m compare run --tasks $COMPARE_WORK/tasks/multihiertt --agent codex --model $BACKBONE_MODEL

The first command downloads the development file (if it is not cached) and writes three instances
under `$COMPARE_WORK/instances/`; the second turns the materialized instances into Harbor tasks; the
third runs the coding agent on them and scores the answers.

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and checks the source file; separates the input fields from the gold fields |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables, the staged document and the gold record of one instance |
| `evaluator.py` | `evaluate(...)` per instance and `aggregate(...)` over a run |
| `_official_moca_executor.py`, `_official_moca_config.py` | third-party: MoCA-Agent's answer comparison (MIT), unmodified apart from an origin header |
| `_official_mh_evaluate.py`, `_official_mh_utils.py`, `_official_mh_program_generation_utils.py`, `_official_mh_span_selection_utils.py` | third-party: the official MultiHiertt scorer, https://github.com/psunlpgroup/MultiHiertt at commit `45bd9ccdf3142ea059bd5e69c0afb83437fa539c` (MIT), unmodified apart from an origin header |
| `run_policy.json` | web mode, number of attempts, instance counts, metric, the paired SOTA agent |
| `benchmark_spec.json`, `generator_summary.json` | sources, instance counts, scorer notes, the score of a constant-answer baseline |
