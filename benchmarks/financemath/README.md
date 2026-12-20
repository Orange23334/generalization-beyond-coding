# FinanceMath

FinanceMath measures knowledge-intensive mathematical reasoning in finance: each problem needs
college-level finance knowledge and a multi-step calculation, and some problems come with tables.
The answer is a number (a made-up illustration: "A bond pays a 5% annual coupon for three years;
what is its price at a 4% yield?").

## Data

- Source: https://github.com/yale-nlp/FinanceMath, file `data/validation.json`. `dataset_adapter.py`
  reads it from the `main` branch on every materialize call; it is not pinned to a commit and is
  not cached on disk. The same data is on Hugging Face as `yale-nlp/FinanceMath`, where access is
  gated (approved automatically).
- License: the dataset card on Hugging Face states MIT; the GitHub repository states no license.
- Split: the public validation split, 200 problems. The authors withhold the answers of the test
  split.
- The data is not part of this repository; you obtain it from its authors under their terms.

## Instances in the paper

The row of the paper's results table compares the two agents on all n = 200 validation problems.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize financemath --ids benchmarks/financemath/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks financemath --prompt-form v1` (the `emit_options` of that file).

## Metric and scorer

The metric is accuracy under the benchmark's official numeric matching rule: an answer is correct
within a relative tolerance of 0.15%, and the rule also accepts an answer that differs from the
reference by an exact power of ten or in sign, because it compares absolute values. `evaluator.py`
is our adaptation of that rule (`utils/evaluation_utils.py` in the benchmark's repository) for
scoring one answer at a time. No judge model is involved. The task asks for the Python program
that computes the answer as well as the number; only the number is scored. A constant answer scores
0.02.

The upstream file `utils/evaluation_utils.py`, a reference copy that no code here imports, is not
included in the repository because the FinanceMath GitHub repository states no license; it is at
https://github.com/yale-nlp/FinanceMath, commit `bdddc58655947475da852e241b96a7dbd1478742`.

## Web access

`web_mode` is `none`. The coding agent's container reaches the model endpoint and nothing else, and
the model provider's built-in web search is switched off. The question and its tables are given in
the prompt.

## Resources

No index, database, service or GPU is needed. The task image installs `scipy`, which three of the
problems need for the normal distribution; the scorer uses the Python standard library only.

## SOTA agent

MoCA-Agent (MoCA* in the paper's table: the released code, which lacks one unreleased component),
https://github.com/UBC-NLP/MoCA-Agent, commit `f8004486749f`. The recipe that sets it up
and runs it on the shared backbone is in `sota_agents/moca_agent/`.

## Commands

    python -m compare.harness.materialize financemath --n 3
    python -m compare emit financemath
    python -m compare run --tasks $COMPARE_WORK/tasks/financemath --agent codex --model $BACKBONE_MODEL

The first command downloads the validation file and writes three instances under
`$COMPARE_WORK/instances/`; the second turns the materialized instances into Harbor tasks; the third
runs the coding agent on them and scores the answers.

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads the validation split and returns one row |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables and the gold record of one instance |
| `evaluator.py` | `evaluate(...)`: normalizes the answer and applies the numeric matching rule |
| `run_policy.json` | web mode, number of attempts, instance counts, metric, the paired SOTA agent |
| `benchmark_spec.json`, `generator_summary.json` | sources, instance counts, scorer notes, the score of a constant-answer baseline |
