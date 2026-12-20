# InsightBench (`insightbench`)

## What it measures

InsightBench tests end-to-end business data analysis: given an analysis goal and one table (two
for nine instances), the agent has to explore the data and report the insights it finds. The
answers are graded against the insights that the benchmark's authors planted in each dataset.

A made-up illustration of a goal: "Find out why ticket resolution slowed down in the second half
of the year."

## Data

- Source: `ServiceNow/insight-bench` on GitHub (https://github.com/ServiceNow/insight-bench),
  commit `33c27c1282cb7ed73267d36fb84e27b6ea8aac2b`; license MIT. Fallback mirror: the Hugging Face
  dataset `ServiceNow/insight_bench` (https://huggingface.co/datasets/ServiceNow/insight_bench),
  revision `fd1a1cad6ee96be83d1949db1a3eef6b7b992934`; license CC BY 4.0 as stated on its card.
- The adapter also downloads the DataSTORM repository archive
  (https://github.com/stanford-oval/DataSTORM, commit `29ba2031290e40a388ce548582d4e43bbac05d72`,
  Apache-2.0) and reads from it only the published per-dataset scores, which the evaluator uses
  for a paired interval. If that download fails, those columns are empty and the score is
  unaffected.
- Neither is part of this repository. On first use `dataset_adapter.py` downloads both archives
  into `$COMPARE_WORK/datasets/insightbench/` (about 46 MB) and checks a content digest of the
  100 task files and their tables. You download the data yourself under the licenses above.

## Instances

The build holds all 100 datasets (`flag-1` to `flag-100` become instances 0 to 99), in seven
domains. They rest on 48 distinct tables, one of which serves 31 instances, so the instances are
not independent; `aggregate()` reports a table-clustered standard error. The emitter refuses a
prefix of the materialized instances that leaves a domain out. The paper's row uses 25 of the
100, a sample stratified by domain.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize insightbench --ids benchmarks/insightbench/paper_sample.json` materializes exactly these instances. The row uses the prompt variant `INSIGHTBENCH_PROMPT=official`, which is the default, and the default emission, `python -m compare.harness.emit_tasks insightbench` (the `emit_options` of that file).

## Metric and scorer

Insight-level G-Eval with a judge model: for every gold insight the best-matching predicted
insight is scored, the scores are averaged per dataset and then over datasets (0-100 scale). The
judge is `gpt-4o`, called by the benchmark's own scorer with `top_logprobs=5`; the score is the
expectation over the five most likely rating tokens, so the judge endpoint must return token
log-probabilities. The four `_official_*.py` files are the upstream scorer (MIT), unmodified;
`evaluator.py` calls them, caps upstream's retry loop and runs the pair comparisons in threads.

Settings of the verifier: `OPENAI_API_KEY`, `OPENAI_BASE_URL` (the endpoint that serves the
judge), `INSIGHTBENCH_JUDGE_MODEL` or `JUDGE_MODEL` (the name under which that endpoint serves
`gpt-4o`), optional `INSIGHTBENCH_JUDGE_WORKERS` and `INSIGHTBENCH_SCORER=official`. Without a key
an instance is reported as not graded, never as zero. One instance costs up to
(number of gold insights) x (number of predicted insights) judge calls.

A solver that never opens the table and submits generic sentences scores about 28 on this metric
(`generator_summary.json`, `null_solver`), because the metric has no precision penalty.

## Network policy

`web_mode` is `open_web`: the coding agent's container has unrestricted network access and its web
search tool is on. The SOTA agent can send questions to a web search service, so the coding agent
gets the web as well, and the SOTA agent runs under the same open network. No host list is involved.

## Prompt variants

`generator.py` writes one of two instructions, chosen by the environment variable
`INSIGHTBENCH_PROMPT` at the moment an instance is materialized. `official` (the default) is the
benchmark's official instruction only: the analyst role, where the table is and the analysis goal.
This is the prompt of the paper's InsightBench row. `with_hints` is the same text followed by
seven added sentences that tell the agent to compute its findings from the data, how one insight
should be written, how many insights to return, how the answer is scored, and that show one
example insight from an unrelated dataset; this is the instruction of the InsightBench ablation in
the paper's appendix, where it is combined with DataSTORM's steps. The two variants differ in
`instruction.md` and in nothing else (tables, gold record, answer format and scorer are the same).
An instance that is already materialized keeps its variant, so pass `--force` to
`compare.harness.materialize` when you switch:
`INSIGHTBENCH_PROMPT=with_hints python -m compare.harness.materialize insightbench --all --force`.

## Resources a run needs

- A judge endpoint that serves `gpt-4o` with `logprobs` and `top_logprobs` (see above).
- `pandas` and `numpy` in the task image (`environment_pip` in `generator_summary.json`).
- No index, database or GPU for the coding agent. The SOTA agent needs a PostgreSQL database
  loaded with the tables; see its recipe.

## SOTA agent

DataSTORM, https://github.com/stanford-oval/DataSTORM, commit `29ba2031290e`. The recipe is in
`sota_agents/datastorm/`.

## Run

    python -m compare.harness.materialize insightbench --n 3
    python -m compare emit insightbench
    python -m compare run --tasks $COMPARE_WORK/tasks/insightbench --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and verifies the sources, loads one instance |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables, stages the table(s), writes the gold record |
| `evaluator.py` | `evaluate()` for one answer (calls the judge), `aggregate()` for the benchmark score |
| `_official_eval_utils.py`, `_official_metrics.py`, `_official_metrics_utils.py`, `_official_prompts.py` | the upstream scorer of `ServiceNow/insight-bench`, with an origin header |
| `run_policy.json` | network mode, attempts, instance counts, the paired SOTA agent |
| `benchmark_spec.json` | identity and public resources of the benchmark |
| `generator_summary.json` | build facts, packages of the task image, the no-work floor |
