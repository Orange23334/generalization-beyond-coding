# MatSciBench

MatSciBench measures reasoning in materials science on college-level textbook problems that need
domain knowledge, precise calculation and several reasoning steps. The answer is a number, a tuple
of numbers, or a formula (a made-up illustration: "Compute the theoretical density of a metal with
an FCC structure, given its atomic radius and atomic weight.").

## Files that are not included

The three scorer modules `_official_grader.py`, `_official_rule_judge.py` and
`_official_auto_judge.py`, and `generator.py`, are not included in the repository because the
MatSciBench project states no license; the scorer modules come from
https://github.com/Jun-Kai-Zhang/MatSciBench at commit `042be2852ea6005a021d03f6501b0a56349bbda0`
(`evaluation/grader.py`, `evaluation/rule_judge.py`, `evaluation/auto_judge.py`), and `generator.py`
quotes a value from the dataset in its instruction text.

To score answers, fetch the three files from that commit, save them in this folder under the names
above, and make these import-only changes (no scoring rule changes):

- `_official_grader.py`: no change. Its sha256 is
  `b2733f1cd5fb5cdb9d60b84bfa55372ffb5b38ffb11745a088b870d61e1dddae`.
- `_official_rule_judge.py`: the import `from evaluation.grader import math_equal` reads from
  `_official_grader` instead.
- `_official_auto_judge.py`: the imports from `evaluation.grader` and `evaluation.rule_judge` read
  from `_official_grader` and `_official_rule_judge`; the imports of `tqdm`, `openai`,
  `evaluation.prompts` and `evaluation.model_registry` are wrapped so that the module loads without
  them (they serve only the progress bar and the optional LLM judge, which is not used).

`dataset_adapter.materialize_sources()` compares the sha256 of `_official_grader.py` and
`_official_rule_judge.py` with the digests of the copies used for the paper (`GRADER_SHA256`,
`RULE_JUDGE_SHA256`) and stops when they differ.

## Data

- Source: `JunkaiZ/MatSciBench` on Hugging Face (https://huggingface.co/datasets/JunkaiZ/MatSciBench),
  file `MatSciBench.parquet`, pinned to revision `a8ddd710ba59818709b20f0e9cfc984aaa7a7f81` and
  checked against a sha256 digest.
- License: none stated by the authors, neither on the dataset card nor in the GitHub repository.
  The data is not part of this repository; `dataset_adapter.py` downloads the file on the first
  materialize call into `$COMPARE_WORK/datasets/matscibench/` (or into `$MATSCIBENCH_CACHE` when
  that variable is set). Check with the dataset's authors which use they permit.
- Split: the 1,025 text-only problems of the 1,340 (those without an image): 956 with a numeric
  answer and 69 with a formula answer.

## Instances in the paper

The row of the paper's results table compares the two agents on n = 244 problems: a seeded 25%
sample of the 1,025 text-only problems stratified by answer type (256 problems), minus 12 problems
that are removed from both sides because an agent's trace reached the problem's own published
solution.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize matscibench --ids benchmarks/matscibench/paper_sample.json` materializes exactly these instances. The prompts of the row are the default emission, `python -m compare.harness.emit_tasks matscibench` with no further option (the `emit_options` of that file are empty; its `emit_note` names the four files to put in place first).

## Metric and scorer

The metric is accuracy under the benchmark's own rule judge. A numeric answer is correct within a
relative tolerance of 5%; a problem with several answers needs every value, in order, and the right
number of values; a formula answer is correct when it is symbolically equivalent to the reference
(sympy). No judge model is involved: the benchmark's optional LLM judge for formulas is off, as it
is by default upstream. One problem has an empty reference answer and cannot be scored as correct.

## Web access

`web_mode` is `open_web`. The coding agent's container has unrestricted network access and the
model provider's built-in web search is on, because the SOTA agent searches the web as part of its
method. Reference answers and worked solutions of these problems are public, so every trace should
be checked for pages that contain an instance's own solution; the paper's appendix on leakage
control describes how such instances are handled, and the 12 problems removed from the row are such
cases.

## Resources

No index, database, service or GPU is needed. The scorer needs the Python packages `sympy`, `regex`
and `latex2sympy2`, which the emitted task image installs; the loader needs `pandas` with a parquet
engine.

## SOTA agent

S1-NexusAgent, https://github.com/CASIA-LM/S1-NexusAgent, commit `be56be5e22b2`. The recipe that
sets it up and runs it on the shared backbone is in `sota_agents/s1_nexusagent/`.

## Commands

Once the four files named above are in place:

    python -m compare.harness.materialize matscibench --n 3
    python -m compare emit matscibench
    python -m compare run --tasks $COMPARE_WORK/tasks/matscibench --agent codex --model $BACKBONE_MODEL

The first command downloads the dataset file (if it is not cached) and writes three instances under
`$COMPARE_WORK/instances/`; the second turns the materialized instances into Harbor tasks; the third
runs the coding agent on them and scores the answers.

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and checks the dataset file; selects the text-only problems; separates the question from the gold record |
| `evaluator.py` | `evaluate(...)` per instance (calls the rule judge) and `aggregate(...)` over a run |
| `run_policy.json` | web mode, number of attempts, instance counts, metric, the paired SOTA agent |
| `benchmark_spec.json`, `generator_summary.json` | sources and digests, instance counts by type and difficulty, scorer notes, the score of a constant-answer baseline |
