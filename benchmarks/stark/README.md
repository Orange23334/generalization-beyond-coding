# STaRK-PrimeKG

STaRK measures retrieval from a semi-structured knowledge base: a query combines relational
constraints with textual properties, and the answer is the set of entities that satisfy both.
This folder covers STaRK's PRIME dataset, a precision-medicine knowledge base (PrimeKG) with
129,375 nodes of ten types and about 4 million typed relations; the agent returns a ranked list
of node ids. (A made-up illustration: "Which drugs target a protein that takes part in pathway X
and are contraindicated for patients with disease Y?")

| | |
|---|---|
| Paper row | STaRK-PrimeKG, n = 700: a 25% simple random sample of the 2,801 test queries (seed 20260917) |
| Instance ids of the paper row | `paper_sample.json`; `python -m compare.harness.materialize stark --ids benchmarks/stark/paper_sample.json` materializes exactly these instances. The prompts of the row are the default emission, `python -m compare.harness.emit_tasks stark` with no further option (the `emit_options` of that file are empty) |
| Full set | 2,801 queries, the official synthetic test split of PRIME |
| Metric | Hit@1 (Hit@5, Recall@20 and MRR reported beside it), the benchmark's own scorer, no judge model |
| Web for the coding agent | no (`web_mode: corpus_retrieval`) |
| SOTA agent | ARK, https://github.com/mims-harvard/ark at commit `8d3191b9de1e` (recipe: `sota_agents/ark/`) |

STaRK's other two datasets, AMAZON and MAG, are not part of this folder.

## Data

- address: https://huggingface.co/datasets/snap-stanford/stark
- pinned revision: `88269e23e90587f99476c5dd74e235a0877e69be`
- files used: `qa/prime/stark_qa/stark_qa.csv` (queries and gold ids, 2 MB),
  `qa/prime/split/test.index` (the test query ids), `skb/prime/processed.zip` (the knowledge
  base, 28 MB)
- license: CC BY 4.0, as stated on the dataset card. The STaRK code
  (https://github.com/snap-stanford/stark) and PrimeKG are under the MIT License.

This repository contains no STaRK data. `dataset_adapter.py` downloads the three files from the
pinned revision the first time an instance is materialized, into
`$COMPARE_WORK/datasets/stark/`, and builds the corpus that is staged with every task from them
(`corpus/prime/nodes.jsonl.xz` and `edges.csv.xz`, 17.5 MB together). Building the corpus needs
`numpy`. By running the materializer you download the data under the license above.

## Task format

Every task stages the whole knowledge base as two compressed files under `/workspace/data`:

- `nodes.jsonl.xz`: one JSON object per node with its id, type, name, source and the document
  text that the benchmark's own BM25 baseline indexes;
- `edges.csv.xz`: one typed, undirected relation per row.

Any of the 129,375 nodes may be an answer; nothing is shortlisted. The container has python and
numpy and no embedding model, vector index or retrieval library: the agent builds whatever index
it needs. It returns at most 100 node ids, best first, as `ranked_ids`.

## Scoring

`_stark_qa_evaluator.py` is a verbatim copy of `stark_qa/evaluator.py` (snap-stanford/stark at
commit `b246b9490b1d`, MIT License), the class the official leaderboard uses. `evaluator.py`
calls it over the full candidate pool with the leaderboard's metric list and its rule that only
the first 100 submitted ids count. Two things differ from the leaderboard, both stated in the
file: a query without a usable submission scores zero instead of leaving the denominator, and
the scores passed to the scorer are shifted to be positive, because `torchmetrics` 1.8 and later
otherwise return 0 for Recall@20 and MRR. The verifier needs `torch` and `torchmetrics==1.9.0`
(installed in the task image) and no network or credentials.

## Running the coding agent

The agent's network policy admits the model endpoint and nothing else, and its web search tool
is off. No GPU, database or external index is needed. Disk space matters: each emitted task
carries its own 17.5 MB copy of the knowledge base, so the 700 tasks of the paper's row take
about 12 GB and all 2,801 about 49 GB.

    python -m compare.harness.materialize stark --n 3
    python -m compare emit stark
    python -m compare run --tasks $COMPARE_WORK/tasks/stark --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads the pinned files, builds the staged corpus, returns one query with its gold ids |
| `generator.py` | writes one instance (instructions, query, links to the shared corpus, gold record) |
| `evaluator.py` | `evaluate()` for one ranking and `aggregate()` for a run |
| `_stark_qa_evaluator.py` | the benchmark's scorer, copied verbatim (MIT License) |
| `run_policy.json` | network mode, instance counts, metric, the paired SOTA agent, published scores of other systems |
| `generator_summary.json` | packages of the task image, source digests, scores of solvers that ignore the query, limitations |
| `benchmark_spec.json` | name and source addresses |
