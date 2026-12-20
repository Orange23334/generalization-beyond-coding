# CacheRAG on CRAG (KG): notes

## What the agent is

CacheRAG answers knowledge-graph questions by planning calls of a knowledge-graph API and reusing
cached plans. Code: https://github.com/ysunbp/CacheRAG-code, commit
`db58ba5f5cfdde70ea64080f0a5fc3020d48449e`, script `scripts/crag-cacherag-deepseek-exp.py`. It runs on
the 578 questions of the CRAG public test split that the knowledge graph can answer (splits head,
torso, tail: 187, 203 and 188 items). Per question:

1. a local Llama-3.1-8B-Instruct router picks the domain and adjusts the knowledge-graph descriptions;
2. the planner model (DeepSeek's `deepseek-chat` in the agent's paper, the shared backbone here)
   selects calls of the CRAG mock API, with examples retrieved from a cache of earlier plans;
3. the calls go to the mock API server and to direct reads of its knowledge-graph files; a chained
   re-planning loop of up to five rounds refines the retrieval; when a check finds the retrieved
   content insufficient, the script substitutes knowledge-graph results the authors retrieved
   offline (`results/kg_preprocessed.json`);
4. the planner model answers from the retrieved content.

Every successful plan is written back into the plan cache.

## Patches

Applied in this order to the one driver script. They are not included in the repository (see
README.md). Every default is upstream's own value.

| patch | what it changes | why | switch back |
|---|---|---|---|
| `0001-env-endpoint-model-router-paths.patch` | Endpoint and key from `OPENAI_BASE_URL` / `OPENAI_API_KEY` (upstream hard-codes placeholders). Planner model from `CRAG_LLM_MODEL` (five sites). `temperature=0.0` omitted when `CRAG_OMIT_TEMPERATURE=1`. Router path from `CRAG_ROUTER_MODEL_DIR`. The structure plan cache is read from `auto-gen-cache/updated_example_cache_crag.pkl` of the repository. `kg_cache/` is created before it is written. The main block loops over `CRAG_SPLITS`, takes the first `CRAG_LIMIT` items when set, writes to `CRAG_OUTPUT_DIR`, and with `CRAG_SKIP_DONE=1` skips items already answered. A one-line plan no longer raises in `parse_function_call`. | The released script cannot start as it is: placeholder credentials, a cache path on the authors' machine, a gated router repository. The backbone accepts only its default temperature and rejects 0.0. The backbone sometimes writes a plan with no newline after the function tag, which crashes the parser and ends the split. | Unset variables give upstream's values (`deepseek-chat`, temperature 0.0, `meta-llama/Llama-3.1-8B-Instruct`, all splits). The cache path, the `kg_cache/` creation, the output folder (default `../output/crag_rerun/`) and the parser guard have no switch. |
| `0002-rate-limit-backoff-fail-loudly.patch` | `attempt_api_call` waits out rate-limit errors (`CRAG_RATE_LIMIT_RETRIES`, default 10, waiting 15 s times the attempt number), retries connection errors as upstream does with a 2 s pause, re-raises other errors and raises when retries are exhausted. | Upstream retries three times without a pause and returns `None`, which crashes two calls later; a run of this agent must not be interrupted (next section). | No switch. |
| `0003-reasoning-effort-switch.patch` | Sends `reasoning_effort` when `CRAG_REASONING_EFFORT` is set. | Every agent of the comparison sends reasoning effort medium explicitly; upstream sends none. `run.sh` sets `CRAG_REASONING_EFFORT=medium` unless the caller sets another value. | `run.sh` always sends an effort (unset or empty means `medium`); another value, for example `CRAG_REASONING_EFFORT=high` with `run --env`, is sent as given. |

## Operating point

The released driver has no options: lambda 0.5 (hence the `-2` suffix of the answer files), up to
five planning rounds, the two plan caches shipped in `auto-gen-cache/` as the starting cache. These
are constants of the script that produced the answer files upstream released; the recipe changes
none of them.

## Services and data to prepare

- GPU and router. About 16 GB of GPU memory. The router weights (about 15 GB) are loaded from
  `CRAG_ROUTER_MODEL_DIR`, or from the snapshot of `unsloth/Llama-3.1-8B-Instruct` in `$HF_HOME`
  (an ungated mirror of the weights; the original repository is gated), at revision
  `4699cc75b550f9c6f3173fb80f4703b62d946aa5` of that mirror. The run's network policy
  does not open the model hub, so the weights must be local before the run.
- Mock API server. `docker run -d --name crag-mock-api -p 127.0.0.1:8000:8000
  aicrowd/kdd-cup-24-crag-mock-api:v1`; wait for "Uvicorn running". `CRAG_SERVER` names another
  address. The server is local, so it must be covered by `NO_PROXY`.
- Mock API files in the clone. The driver imports `pycragapi` from
  `mockapi/crag-mock-api/apiwrapper/` and reads `mockapi/crag-mock-api/cragkg/` (about 4.3 GB)
  directly. Copy both folders out of the image and place or link them there.
- Data archive. Unzip `CacheRAG-20260705T031737Z-3-001.zip` (repository root) in the clone; it
  provides `data/crag-htt-updated/*.jsonl` and `results/{time_extracted,kg_preprocessed}.json`.
- Environment: Python 3.11 from `requirements.lock`, at `<clone>/.venv` (or `AGENT_VENV`) (upstream's `requirements.txt` is a conda export
  of a much larger environment). `lxml` is needed to load one shipped pickle.
- Scoring needs the benchmark's materialized instances, the `openai` and `tokenizers` packages (both
  are in the agent's environment: `score --python <clone>/.venv/bin/python`), and the benchmark's
  judge model on the endpoint (`JUDGE_MODEL` or `CRAG_EVAL_MODEL`; the evaluator's default is the
  judge of the paper). The scorer calls the judge, so run it with `score --metered`.
- Settings of a run are the environment variables listed at the top of `run.sh`; export them, or
  pass one with `run --env NAME=VALUE`.

## Order dependence

Within a split the answers depend on the order: the plan cache starts from the shipped files and
grows by one plan per successful item, and later items retrieve from it. The cache lives in memory
and is reloaded from disk at the start of each split, so the three splits are independent of one
another. Consequences:

- run each split from its first item, in file order, in one process, with one worker;
- do not resume. `CRAG_SKIP_DONE=1` continues a stopped split, but from the shipped cache without
  the plans of the items already answered, which changes the remaining answers. Re-run the whole
  split instead (`CRAG_SPLITS=tail` with a new output folder) and score the answer files together
  with `score.py --files`;
- the id file of a run must name the whole set; the driver cannot select instances.

## Checks against silently wrong runs

1. 578 records, each interaction id once, no empty answers: count the lines of the three
   `full-backup-*-test-2.jsonl` files. A split that stopped early still leaves a valid file.
2. The mock API is serving and the knowledge-graph files are in the clone before the start;
   `run.sh` refuses otherwise.
3. All model calls go through the meter on the chat-completions path with the planner model; the
   usage log shows no `temperature` and `reasoning_effort: medium` on every call. The router makes
   no endpoint call.
4. Rate limits. With patch 0002 a rate limit delays the run instead of ending the split; a run
   that still fails raises at the failing item. Do not turn a failure into a resume.
5. Grading. Truthfulness depends on the judge: grade the answers of both agents with the same
   judge model and check `trim_backend == "llama2_pinned"` on every verdict (without the pinned
   tokenizer the 75-token trim falls back to a word count). `scores.aggregate.json` reports instances the
   grader could not grade; they are not counted as wrong, and a score with any of them is not final.
6. Upstream's own evaluation script is not used: it also accepts a substring match, which the
   official CRAG rule does not.
