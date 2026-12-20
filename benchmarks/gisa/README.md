# GISA

GISA (General Information-Seeking Assistant) measures how well a system meets realistic,
human-written information needs by searching the open web, in tasks that combine deep reasoning
with broad aggregation. The answer has one of four fixed shapes: a single item, a set, a list or a
table (a made-up illustration: "List the host city and the year of each of the last five editions
of a given sports event.").

## Data

- Source: `RUC-NLPIR/GISA` on Hugging Face (https://huggingface.co/datasets/RUC-NLPIR/GISA), pinned
  to revision `e7d82d2768e9dde310e0c2c39644636a322ceb5d`: the question file
  `encrypted_question.jsonl` (checked against a sha256 digest) and one reference answer per
  question, `answer/<id>.csv`.
- License: Apache-2.0, as stated by the dataset's authors.
- Size: 373 questions (223 stable, 150 live; 253 table, 50 set, 48 list, 22 item). The live
  questions are refreshed upstream from time to time, which is why the revision is pinned.
- The data is not part of this repository. `dataset_adapter.py` downloads the question file and
  the 373 answer files on the first materialize call into `$COMPARE_WORK/datasets/gisa/` (or into
  `$GISA_CACHE` when that variable is set); you use them under the dataset's license.
- The authors publish the questions encrypted so that their plain text does not appear online. The
  adapter decrypts them locally with the method of the dataset card. Do not publish the decrypted
  questions or the materialized instances.

## Instances in the paper

The row of the paper's results table compares the two agents on n = 50 questions: half of the
100-question subset (`gisa_100`) that the SOTA agent's repository uses for its own evaluation.

The questions of the paper's row are listed in `paper_sample.json`: `ids` holds GISA's own question
ids and `instance_index` the instance indices of this folder's adapter.
`python -m compare.harness.materialize gisa --ids benchmarks/gisa/paper_sample.json` reads
`instance_index` and materializes exactly these instances. The prompts of the row are the default
emission, `python -m compare.harness.emit_tasks gisa` with no further option (the `emit_options` of
that file are empty).

## Metric and scorer

`evaluator.py` calls the benchmark's official scorer (`_official_gisa_eval.py`) on every answer. No
judge model is involved. As in the paper, the per-instance score is the official metric of the
question's answer type, because the SOTA agent reports its results per answer type: `item_em` for
item answers, `set_f1` for sets, `list_content_f1` for lists and `table_item_f1` for tables
(`per_type_score` in the record; `aggregate(...)` reports its mean as `per_type_score`, for every
agent). The evaluator also records the official exact match over the whole answer (`global_em`,
averaged as `overall_em`) and every metric of the answer type (item exact match, set F1, list F1
with an order score, table row F1 and table item F1), which `aggregate(...)` averages within each
answer type.
The answer is a TSV table with a header row; four of the 373 reference answers cannot be expressed
in TSV, so the ceiling of the exact match is 369/373.

## Web access

`web_mode` is `open_web`. The coding agent's container has unrestricted network access and the
model provider's built-in web search is on: searching the live web is the task. The reference
answers are public files, so the traces of a run should be checked for requests that fetch them.
The instruction that `generator.py` writes says that the answer is scored "by GISA's own scorer",
so the prompt names the benchmark. This is the prompt of the paper's row.

## Resources

No index, database or GPU is needed. The scorer needs the Python packages `pandas` and `numpy`,
which the emitted task image installs. The SOTA agent needs its own search and page-reading
services; see its recipe.

## SOTA agent

SearchOS, https://github.com/antins-labs/SearchOS, commit `31d9e4248f02`. The recipe that sets it up
and runs it on the shared backbone is in `sota_agents/searchos/`. Its published scores take the
best of three runs per question; the paper's setting makes one attempt per question.

## Commands

    python -m compare.harness.materialize gisa --n 3
    python -m compare emit gisa
    python -m compare run --tasks $COMPARE_WORK/tasks/gisa --agent codex --model $BACKBONE_MODEL

The first command downloads the question file and the answer files (if they are not cached) and
writes three instances under `$COMPARE_WORK/instances/`; the second turns the materialized
instances into Harbor tasks; the third runs the coding agent on them and scores the answers. The
question file is not shuffled (its first questions are all live ones), so a small prefix is not a
sample of the benchmark.

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and checks the question file and the answers; decrypts the questions; separates the question from the gold record |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables and the gold record of one instance; the answer-format block of the instruction is the benchmark's own prompt text |
| `evaluator.py` | `evaluate(...)` per instance (calls the official scorer) and `aggregate(...)` over a run |
| `_official_gisa_eval.py` | third-party: the official GISA scorer, https://github.com/RUC-NLPIR/GISA at commit `12f615017fd4e8ac0ba853fdac1fe60d5b1296cb`, `eval_script/run_evaluation.py` (Apache-2.0), unmodified apart from an origin header |
| `run_policy.json` | web mode, number of attempts, instance counts, metric, the paired SOTA agent |
| `benchmark_spec.json`, `generator_summary.json` | sources and digests, instance counts by subset and answer type, scorer notes, the score of answer-free baselines |
