# OOLONG (`oolong`)

## What it measures

OOLONG tests aggregation over a very long context: each question asks for a distributional property
of all records in a context window (the most frequent label, a count, a comparison of two
frequencies, a user, a date), so every record has to be classified and counted, not just located.
This folder builds the synthetic track (OOLONG-synth) at a context length of 262,144 tokens.

A made-up illustration of the question style: "Which label is the most common among the reviews
above?"

## Data

- Source: `oolongbench/oolong-synth` on Hugging Face
  (https://huggingface.co/datasets/oolongbench/oolong-synth), `test` split.
- Revision: the adapter reads the dataset's automatic parquet conversion (`refs/convert/parquet`).
  That branch is not a fixed revision; the adapter checks that the slice it extracts has exactly
  192 rows at the expected context length.
- License: MIT, as stated on the dataset card.
- The data is not part of this repository. On first use `dataset_adapter.py` downloads the parquet
  shards of the test split one at a time, keeps the first 192 rows with `context_len == 262144` in
  dataset order, and writes that slice (about 2 MB) to `$COMPARE_WORK/datasets/oolong/`. You
  download the data yourself under the dataset's license.

## Instances

The build holds 192 instances: the first 192 test-split questions at this context length, in the
labels-off condition (the context column without pre-applied labels, which is OOLONG's default and
the column the SOTA agent reads). They cover 8 context windows. The paper's row uses 79 of the 192,
drawn at random within the context windows.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize oolong --ids benchmarks/oolong/paper_sample.json` materializes exactly these instances. The prompts of the row are the default emission, `python -m compare.harness.emit_tasks oolong` with no further option (the `emit_options` of that file are empty).

## Metric and scorer

OOLONG's partial-credit score, averaged over instances and reported on a 0-100 scale. The scorer
takes the text after the last colon of the answer; labels, users, comparisons and dates are scored
by exact match (with a substring rule for the three comparison wordings), and a numeric answer
scores `0.75 ** |gold - predicted|`. No judge model is involved. `evaluator.py` is adapted from the
official code (`abertsch72/oolong`, commit `0bb7eabe`, MIT).

A solver that reads nothing and always answers "more common" scores 27 on this metric (measured on
the validation-split questions at the same context length; `generator_summary.json`,
`null_solver`), so results should be read against that floor.

## Network policy

`web_mode` is `none`: the coding agent reaches its model endpoint and nothing else, and its web
search tool is off. The task is closed: every answer is a property of the provided context.

## Resources a run needs

- Python packages: `pyarrow` (adapter), `python-dateutil` (scorer).
- The whole context (several hundred KB of text) is delivered in the prompt (`context_delivery:
  in_prompt` in `run_policy.json`), and it is placed before the question (`prompt_order`) because
  the questions refer to "the above data". A prompt of that size does not fit in one command-line
  argument, so Harbor needs the patch in `compare/third_party/harbor/`, which sends an oversized
  prompt through standard input.
- The backbone model needs a context window large enough for that prompt.
- Setting `context_delivery` to `staged_file` writes the context to `data/context.txt` instead.
  That turns the task into file processing and is not the configuration of the paper's row.

## SOTA agent

EnSI-RAG, https://github.com/RamonMeng/EnSI-RAG, commit `021ffa60883a`. The recipe is in
`sota_agents/ensi_rag/`.

## Run

    python -m compare.harness.materialize oolong --n 3
    python -m compare emit oolong
    python -m compare run --tasks $COMPARE_WORK/tasks/oolong --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and caches the slice, loads one instance |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables and the gold record of one instance |
| `evaluator.py` | `evaluate()` for one answer, `aggregate()` for the benchmark score |
| `run_policy.json` | network mode, attempts, instance counts, prompt order, the paired SOTA agent |
| `benchmark_spec.json` | identity and public resources of the benchmark |
| `generator_summary.json` | build facts and the no-work floor |
