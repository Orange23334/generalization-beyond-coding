# BRIGHT (`bright`)

## What it measures

BRIGHT tests reasoning-intensive retrieval: for a query that states a problem, the agent has to
find the documents in a large corpus that help solve it, although they often share few words with
the query. The answer is a ranked list of ten document ids.

A made-up illustration of a query: "Why do some pond plants close their leaves before rain?"

## Data

- Source: `xlangai/BRIGHT` on Hugging Face (https://huggingface.co/datasets/xlangai/BRIGHT),
  revision `3066d29c9651a576c8aba4832d249807b181ecae`.
- License: CC BY 4.0, as stated on the dataset card. The documents come from third-party sites
  with their own terms.
- The data is not part of this repository. On first use `dataset_adapter.py` downloads the
  `examples` and `documents` parquet files of four domains at the pinned revision (about 55 MB)
  into `$COMPARE_WORK/datasets/bright/` and derives one `corpus_<domain>.jsonl` per domain from
  them (about 120 MB). `generator_summary.json` lists the sha256 of the files the paper's build
  used. You download the data yourself under the dataset's license.

## Instances

The build holds 423 queries: all queries of the four domains that the SOTA agent evaluates
(biology 103, earth science 116, economics 103, robotics 101), in that order. Their corpora hold
57,359 / 121,249 / 50,220 / 61,961 documents. The other eight BRIGHT domains are not built, so a
score from this folder is not a twelve-domain BRIGHT score. The paper's row uses 106 of the 423,
a 25% sample drawn by domain.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize bright --ids benchmarks/bright/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks bright --prompt-form v1` (the `emit_options` of that file).

## Metric and scorer

nDCG@10, computed with `pytrec_eval` on binary relevance labels in the way the BRIGHT repository
computes it, and averaged first within each domain and then over the four domains (0-100 scale).
`aggregate()` also reports the average over queries, per-domain scores and recall@10. No judge
model is involved. `evaluator.py` is our own code; it calls `pytrec_eval`.

## Network policy

`web_mode` is `corpus_retrieval`: the corpus travels with the task, the coding agent reaches its
model endpoint and nothing else, and its web search tool is off.

## Resources a run needs

- Python packages: `pyarrow` (adapter), `pytrec_eval` (scorer).
- Disk: every emitted task carries a copy of its domain's corpus (22 to 51 MB), so the full set of
  423 tasks needs about 13 GB. The materialized instances share one corpus file per domain through
  a symbolic link.
- No index is prepared for the coding agent: it receives the raw corpus as `data/corpus.jsonl`
  (one JSON object per line with `id` and `content`) and searches it with its own tools.
- The SOTA agent additionally uses embedding models for retrieval; its recipe states what they
  need.

## SOTA agent

RARG, https://github.com/LeqsNaN/RARG, commit `58ba60e93b86`. The recipe is in
`sota_agents/rarg/`. The best row of the RARG paper, RARG+, depends on a module that is not in the
released code, so the paper's row runs RARG.

## Run

    python -m compare.harness.materialize bright --n 3
    python -m compare emit bright
    python -m compare run --tasks $COMPARE_WORK/tasks/bright --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and caches the four domains, builds the corpus files, loads one instance |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables, links the corpus, writes the gold record |
| `evaluator.py` | `evaluate()` for one ranked list, `aggregate()` for the benchmark score |
| `run_policy.json` | network mode, attempts, instance counts, the paired SOTA agent |
| `benchmark_spec.json` | identity and public resources of the benchmark |
| `generator_summary.json` | build facts, file digests, the no-work floor |
