# SciTab

SciTab measures whether a system can verify a scientific claim against a table taken from the paper
the claim is about. Each claim is labeled as supported by the table, refuted by it, or not decidable
from it, and many claims need several reasoning steps over the table's numbers (a made-up
illustration: "Model B improves over model A on both test sets.").

## Data

- Source: https://github.com/XinyuanLu00/SciTab, file `dataset/sci_tab.json`, pinned to commit
  `217cfbd71ebf39ba26a0938f0d87a9fce560e0fe`.
- License: MIT, as stated in that repository.
- Size: 1,224 claims in three classes (supports, refutes, not enough info). The release has no split.
- The data is not part of this repository. `dataset_adapter.py` downloads the file on the first
  materialize call and caches it as `$COMPARE_WORK/instances/scitab/_cmp/_source_cache/sci_tab.json`,
  that is, next to the materialized instances and not under `$COMPARE_WORK/datasets/scitab/`, where
  the other benchmarks keep their downloads; you use it under the dataset's license.

## Instances in the paper

The row of the paper's results table compares the two agents on n = 306 claims: a seeded 25% sample
of the 1,224, stratified by gold label.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize scitab --ids benchmarks/scitab/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks scitab --prompt-form v1` (the `emit_options` of that file).

The SOTA agent's own paper reports its score on a 429-claim test portion that it creates with its
split script. `paper_test_split_429.json` lists that portion (indices in the released order) so that
a run can also be read on the same claims as the published score.

## Metric and scorer

The headline metric is accuracy over the three labels, by exact match of the extracted label; the
3-class macro-F1 is reported alongside. The SciTab repository ships no scorer, so `evaluator.py` is
our implementation of the two numbers that the SOTA agent's paper reports. `evaluate(...)` extracts
one label per answer and `aggregate(...)` computes both numbers with their intervals over a run.
No judge model is involved. A constant answer scores 0.3734 accuracy on the full set.

## Web access

`web_mode` is `none`. The coding agent's container reaches the model endpoint and nothing else, and
the model provider's built-in web search is switched off. The claim, the table and its caption are
given in the prompt.

## Resources

No index, database, service or GPU is needed, and the scorer uses the Python standard library only.

## SOTA agent

CoT+MIPROv2 (DSPy), https://github.com/xiaodu0123/tabfact-prompt-optimization, commit
`df4beb245b57`. The recipe that sets it up, runs its instruction optimizer on the shared backbone
and evaluates it is in `sota_agents/tabfact_dspy/`. The SOTA agent reads rows from which special
formatting tags are removed, as its repository describes, while the coding agent reads the released
rows; `run_policy.json` records both pipelines under `data_pipeline`.

## Commands

    python -m compare.harness.materialize scitab --n 3
    python -m compare emit scitab
    python -m compare run --tasks $COMPARE_WORK/tasks/scitab --agent codex --model $BACKBONE_MODEL

The first command downloads the dataset file (if it is not cached) and writes three instances under
`$COMPARE_WORK/instances/`; the second turns the materialized instances into Harbor tasks; the third
runs the coding agent on them and scores the answers.

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads the pinned file; builds the prompt fields and the gold record of a row |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables and the gold record of one instance |
| `evaluator.py` | `evaluate(...)` per instance and `aggregate(...)` over a run |
| `paper_test_split_429.json` | the 429-claim test portion of the SOTA agent's paper, with the commands and hashes that reproduce it |
| `run_policy.json` | web mode, number of attempts, instance counts, metric, the paired SOTA agent |
| `benchmark_spec.json`, `generator_summary.json` | sources, instance counts, scorer notes, the score of a constant-answer baseline |
