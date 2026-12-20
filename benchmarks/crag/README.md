# CRAG (knowledge-graph questions)

CRAG, the Comprehensive RAG Benchmark behind the KDD Cup 2024 challenge, measures whether a system
answers short factual questions in five domains (finance, sports, music, movie, open) correctly from
retrieved knowledge, and it scores a wrong answer below a missing one. This folder holds the 578
knowledge-graph questions of the public test split, answered from knowledge-graph results only.

A task looks like this (made-up illustration): "How many home games did the Riverton Owls win in
2021?", asked at a stated query time, with the knowledge-graph records about that team as evidence.

## Files that are not included

`_official_scorer.py` and `_official_templates.py`, the two scorer files that `evaluator.py` loads,
are not included in the repository because CRAG is released under CC BY-NC 4.0; they come from
`https://github.com/facebookresearch/CRAG` at commit `ad1518887dd4d9ebcd7de95388c7a62751e7705c`
(`local_evaluation.py` and `prompts/templates.py`).

To score this benchmark, place both files in this folder before you emit tasks:

- `_official_templates.py` is `prompts/templates.py`, unchanged
  (SHA-256 `adf6eb07eb08b8bae9cebe76465db4857eedf4855f29efb9b43bacf03eff2fcf`).
- `_official_scorer.py` is `local_evaluation.py` (md5 `352a7ad81512a99b2f251663e923924b`) with the
  repairs below. The upstream file does not run as published; each repair is the smallest edit that
  makes a line run. None changes a scoring rule; repair 7 changes one outcome: a judge call that
  fails is recorded as not graded, where upstream counts the answer as wrong.
  1. The "I don't know" check reads `prediction_lowercase` before it is assigned (upstream L215):
     assign it from the trimmed prediction before the check.
  2. `ground_truths_list[_idx].strip()` turns the list of gold answers into a string, so the loop
     iterates characters (L210): accept a string or a list and normalise to a list of stripped
     strings.
  3. The default judge name fails the `"chat" in name` gate and falls into `NotImplementedError`
     (L200, L284), and the Llama branch was never written (L275): run the OpenAI-compatible chat
     branch for every judge name.
  4. The function takes four arguments and its own `__main__` calls it with five (L185, L291): add
     an optional trailing `client` argument.
  5. `LlamaTokenizerFast.from_pretrained("tokenizer")` runs at import and the repository has no
     `tokenizer/` folder (L20): load the Llama-2 tokenizer from
     `hf-internal-testing/llama-tokenizer` at revision `d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`
     (digest-checked) through the `tokenizers` package, keep the slice `[1 : 75 + 1]`, and fall back
     to a declared word-count proxy (reported as `trim_backend: word_proxy`) when the file cannot be
     fetched. The module exposes `tokenizer_backend()`.
  6. `loguru` and `tqdm` are imported when present and replaced by no-op shims when not.
  7. The judge call retries every exception with backoff (upstream retries two exception types and
     counts any other failure as a wrong answer), probes `response_format` support once per
     process, and raises `JudgeUnavailable` when the retries are exhausted.
  8. `evaluate_predictions(queries, ground_truths_list, predictions, model_name, client)` returns,
     besides upstream's counts, `per_item` records with `category`, `route`, `judged` and
     `trimmed_prediction`, which `evaluator.py` reads.

Without the two files, `evaluator.py` still classifies an empty answer as missing; every other answer
is recorded as not graded (`stage: preflight`), never as a score.

## Data

| | |
|---|---|
| Questions | `https://github.com/facebookresearch/CRAG`, file `data/crag_task_1_and_2_dev_v5.jsonl.bz2` (739 MB) |
| Pinned revision | commit `ad1518887dd4d9ebcd7de95388c7a62751e7705c`; the adapter checks the file's SHA-256 |
| License stated by the authors | CC BY-NC 4.0 (the repository's LICENSE) |
| Knowledge-graph evidence | `https://github.com/ysunbp/CacheRAG-code`, commit `db58ba5f5cfdde70ea64080f0a5fc3020d48449e`, file `CacheRAG-20260705T031737Z-3-001.zip` (193 MB), member `CacheRAG/results/kg_preprocessed.json`; SHA-256 checked |
| License of the evidence bundle | the CacheRAG repository states no license |
| Instances | 578: `split == 1` and `popularity` in head (187), torso (203), tail (188); 43.3% of the 1,335 public test questions |

No data is included in this repository. `materialize` downloads both files into
`$COMPARE_WORK/datasets/crag/` (about 1 GB) and derives the 578-question set; you use them under the
terms above, which for CRAG exclude commercial use. The file must be version 5 of the release:
version 4, which CRAG's documentation still links, has no `popularity` field. The gold answers
(including the alternative answers of 33 questions) stay in `instance_result.json` and are never
shown to the agent.

This is not "CRAG Task 2": it is Task 2 with the web input removed, the variant that CacheRAG
evaluates, and its score does not sit on an official CRAG leaderboard axis.

## The paper's row

The row CRAG (KG) uses all **578** instances, in the benchmark's official setting: the coding agent
queries CRAG's mock knowledge-graph API itself, as CacheRAG does. The section "Building the paper's
row" gives the commands; the instance ids are in `paper_sample.json`, whose `emit_options` list the
same steps.

## Metric and scorer

The score is **truthfulness**: the share of correct answers minus the share of hallucinated ones,
`(2 * n_correct + n_miss) / n - 1`, the metric the KDD Cup awarded on. An answer that says
"I don't know" (or an empty answer) counts as missing, which costs nothing; a wrong answer counts
as hallucinated. The per-instance reward is accuracy (1 or 0); `aggregate()` computes truthfulness
and reports accuracy, hallucination and missing per popularity tier and per domain.

The scorer is CRAG's official one, called and not reimplemented: an exact match is correct without
a judge, answers are trimmed to 75 Llama-2 tokens, and the remaining answers go to a **judge model**
with CRAG's official prompt. CRAG's stated judges can no longer be run, so the judge is a
substitution: `claude-sonnet-4.5` in the paper, for the coding agent and the purpose-built agent.
The scorer reads, from the verifier's environment:

- `OPENAI_API_KEY`, `OPENAI_BASE_URL`: an OpenAI-compatible endpoint that serves the judge;
- `CRAG_EVAL_MODEL` or `JUDGE_MODEL`: the judge model (default `claude-sonnet-4.5`);
- `CRAG_TOKENIZER_DIR`: where the Llama-2 tokenizer file is cached (optional).

Scores from different judge models are not comparable. An item whose judge call fails is recorded
as not graded and is left out of the denominator.

## Web access and resources

`web_mode` is `corpus_retrieval`: no web search. In the paper's setting the agent's container
reaches the model endpoint and the benchmark's mock knowledge-graph API, nothing else. The API (the
KDD Cup 2024 mock API over the 4.58 GB mock knowledge graph of the CRAG release) runs as an HTTP
service outside the container, its official Python client is installed in the task image, and the
instruction describes the client. The verifier needs public network access for the judge and for
the tokenizer file.

No GPU is needed for the coding agent.

## Building the paper's row

The emitter writes a staged-file task for every question (`$COMPARE_WORK/tasks/crag/`), and
`tools/make_mockapi_tasks.py` turns that set into the mock-API tasks of the paper
(`$COMPARE_WORK/tasks/crag_mockapi/`). The staged-file set is an intermediate step: run on its own
it is a different setting (see "The staged-file variant" below).

1. Start the mock API server of KDD Cup 2024 on the host's loopback (the image is about 5 GB) and
   wait until `http://127.0.0.1:8000/` answers:

       docker run -d --name crag-mock-api -p 127.0.0.1:8000:8000 aicrowd/kdd-cup-24-crag-mock-api:v1

2. Copy the benchmark's Python client, `apiwrapper/pycragapi.py`, out of that image (`docker cp`).
   The client is not included in this repository (CRAG is released under CC BY-NC 4.0); the builder
   checks its SHA-256.
3. Start the relay on the Docker bridge address. A task container cannot reach the host's loopback,
   so the relay listens on the bridge address (`DOCKER_BRIDGE_IP`, default `172.17.0.1`) and
   forwards the API's endpoint paths, unchanged, to the server. It answers only loopback and
   container clients, and it logs every call with the id of the task that made it:

       mkdir -p $COMPARE_WORK/services
       python benchmarks/crag/tools/crag_api_relay.py --port 52820 --bind 172.17.0.1 \
           --log $COMPARE_WORK/services/crag_api_calls.jsonl

4. Materialize and emit the 578 questions, then build the mock-API tasks from them:

       python -m compare.harness.materialize crag --ids benchmarks/crag/paper_sample.json
       python -m compare.harness.emit_tasks crag
       python benchmarks/crag/tools/make_mockapi_tasks.py --pycragapi pycragapi.py

   The builder writes `$COMPARE_WORK/tasks/crag_mockapi/` and leaves the source set untouched. It
   needs all 578 tasks. Per task it replaces the passage of the instruction that describes the
   staged file by a passage that describes the API and its client, removes the section that names
   the file, drops the staged file from the image, and adds to the image the client, the
   `requests` package and the variable `CRAG_SERVER` (the relay's address followed by
   `/i/<task id>`). The question, the query time, the answer format, `task.toml`, the gold record
   and the scorer are not changed. `--relay-port` must match the relay.
5. Run the coding agent on the mock-API tasks and let its container reach the relay. Web search
   stays off, because the benchmark's `web_mode` is unchanged:

       python -m compare.harness.run_stages --tasks $COMPARE_WORK/tasks/crag_mockapi --agent codex \
           --extra-allow-host 172.17.0.1

The tasks name the relay's address, so the relay and the server must stay up for the whole run. The
relay's log lists the calls of every task; a task id that is absent from it made no call.

## The staged-file variant

The staged-file tasks that `emit_tasks.py crag` writes are not the paper's setting. Each carries, as
`/workspace/data/kg_context.txt`, the knowledge-graph results that CacheRAG's released pipeline
retrieved for that question from the mock API (capped at 512,000 characters; 19 are empty), and the
container reaches only the model endpoint. An agent answers from that file, so retrieval itself is
not measured. `make_mockapi_tasks.py --keep-kg-file` builds a third variant that keeps the staged
file and adds the API.

## SOTA agent

CacheRAG, `https://github.com/ysunbp/CacheRAG-code`, commit `db58ba5f5cfd`. The recipe is in
`sota_agents/cacherag/`.

## Commands

The commands of the paper's row are those of "Building the paper's row". The builder needs all 578
emitted questions, so the mock-API setting has no smaller trial run. A smaller smoke test of the
emitter and the scorer runs on the staged-file variant:

```bash
python -m compare.harness.materialize crag --n 3
python -m compare emit crag
python -m compare run --tasks $COMPARE_WORK/tasks/crag --agent codex --model $BACKBONE_MODEL
```

The instances are ordered by popularity tier, so a prefix is not a sample of the benchmark; the
emitter refuses a prefix of the materialized instances that drops a whole tier or domain.

## Files

| File | Content |
|---|---|
| `dataset_adapter.py` | downloads and checks the two sources, derives the 578-question set, loads one row with its knowledge-graph evidence |
| `generator.py` | `generate_instance(index, benchmark_root)`: question, query time, instructions, the staged evidence file (the input of `tools/make_mockapi_tasks.py`) |
| `evaluator.py` | `evaluate(...)` and `aggregate(...)` around the official scorer (needs the two files named above) |
| `run_policy.json` | web mode, attempts per instance, number of instances to emit, the paired SOTA agent |
| `benchmark_spec.json` | identifiers and source addresses |
| `tools/make_mockapi_tasks.py` | builds the tasks of the paper's setting (mock API) from the emitted staged-file tasks |
| `tools/crag_api_relay.py` | relays the mock API server from the host's loopback to the task containers and logs the calls per task |
| `generator_summary.json` | strata, source digests, the score of constant answers, limitations |
