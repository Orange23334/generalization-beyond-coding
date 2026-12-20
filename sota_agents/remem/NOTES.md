# REMem-I on Test of Time: deployment notes

## The agent

REMem (arXiv:2602.13530) is a memory system for question answering. On Test of Time it extracts
time-scoped facts from the fact lines of each question with an LLM and indexes them for lexical
(BM25) and embedding search. Its iterative variant, REMem-I, answers with an agentic retriever
that, for up to five steps, chooses among lexical retrieval, semantic retrieval, filtering the
extracted facts and answering; if no answer has been given, a forced answer call follows.

The code is the authors' release, `https://github.com/intuit-ai-research/REMem` at commit
`d87840be922c9815a3c97ec24d9c25e4af5c295a`, Apache-2.0. The run uses the release's own Test of Time
runner, `examples/tot_semantic.py`, and the copy of the ToT-Semantic test set that ships with it
(`reproduce/dataset/tot/tot_semantic.json`, 2,800 rows, the same rows in the same order as the
benchmark folder's source). Instance ids are row indices of that file. Do not use
`examples/semantic_qa.py` for this benchmark: it runs four agent steps and another extraction
method, and it does not report the per-type breakdown.

## Patches

Apply the six patches in order. The series was written so that each patch can be reverse-checked
on its own; 0003 and 0004 share `examples/tot_semantic.py`, 0002 and 0005 share
`src/remem/llm/openai_gpt.py`, and neither pair shares a hunk.

| Patch | What it changes | Why it is needed | Restores upstream |
|---|---|---|---|
| `0001-embedding-base-url-from-env` | the address of the local embedding server is read from `REMEM_EMBEDDING_BASE_URL` | upstream hard-codes the port of its own server script; the comparison serves the same model from one shared service | unset (`http://localhost:8001/v1/`) |
| `0002-drop-unsupported-params-and-fail-loudly` | request parameters named in `REMEM_DROP_PARAMS` (default `temperature`) are removed before the call | REMem sets `temperature=0` on every call and the backbone rejects any temperature other than its default, so every call fails | `REMEM_DROP_PARAMS=` (empty) |
| | an API failure is raised again after it is logged | upstream logs the error and continues into an unbound variable; the sample is then counted as processed with no index and scores 0 | reverse the patch |
| `0003-tot-base-url-and-extract-model` | `--llm_base_url` is passed to both model clients | upstream accepts the flag and drops it, so its online mode cannot address any endpoint (CacheOpenAI asserts that a base URL is set) | reverse the patch |
| | the extraction model follows `--llm_name`, or `REMEM_EXTRACT_MODEL` when set | upstream hard-codes `gpt-4.1-mini-2025-04-14` for extraction, so `--llm_name` changes only the question-answering model | `REMEM_EXTRACT_MODEL=gpt-4.1-mini-2025-04-14` |
| `0004-index-keyed-by-dataset-row` | the per-sample memory index is named after the dataset row instead of the position in the run | with `--indices`, two runs on different rows share positions, so a row can be answered on another row's index | reverse the patch |
| `0005-reasoning-effort-medium` | `reasoning_effort` is sent with every call (`REMEM_REASONING_EFFORT`; unset and empty both mean medium) and is part of the reply cache key | upstream sends no effort, so calls run at the endpoint default with nothing recording it; a reply cached at one effort must not answer at another | `REMEM_DROP_PARAMS=temperature,reasoning_effort` removes the field from the request |
| `0006-bm25-topk-clamp-and-no-exit` | BM25 top-k is clamped to the number of facts; a retrieval error returns an empty result | the BM25 library raises when k exceeds the corpus, and upstream then calls `exit(1)`, which ends the whole run without a traceback; some samples hold fewer than 10 facts | reverse the patch |

## Operating point

The paper's Test of Time result (its Table 13, ToT-Semantic) is REMem-I with at most five agent
steps, NV-Embed-v2 embeddings and one model for extraction and question answering. The run keeps
`--agent_max_steps 5`, `--extract_method temporal` and `--embedding_name nvidia/NV-Embed-v2`. Question
answering runs on the backbone model. Fact extraction, which makes about 300 calls per question, runs
on the small model; this split is ours (the paper uses one model), and `REMEM_EXTRACT_MODEL` set to
the backbone model gives the single-model configuration. Both roles send reasoning effort medium.
No sentence about the answer format is added to REMem's prompts.

## What to prepare

1. The clone at the pinned commit with the six patches, and its Python 3.12 environment
   (`requirements.lock`, then REMem itself from the clone without dependencies). `PyStemmer` is
   required and not declared upstream: without it the BM25 tool logs an error and the agent runs
   with one of its two retrieval tools disabled while still reporting a score.
2. The embedding service: `nvidia/NV-Embed-v2` behind an OpenAI-compatible endpoint on the host
   (`REMEM_EMBEDDING_SERVICE`, default `127.0.0.1:8900`), on a GPU with about 31 GB of memory.
3. For the sidecar sandbox, the egress proxy must allow the relay address (`REMEM_RELAY_BIND`,
   default `127.0.0.2`; `network.extra_allow` in the recipe). `prepare.sh` starts the host half of
   the relay and `run.sh` the half inside the sandbox; stop the host half after the run with
   `prepare.sh --stop --out <dir>`. Without a sandbox, set `REMEM_EMBEDDING_BASE_URL` to the service
   (for example `http://127.0.0.1:8900/v1/`) and no relay is used.

## How a sandboxed run is started

`python -m compare sota run remem test_of_time --name <name>` does the following, and stops the host
relay afterwards (`prepare.sh --stop --out "$R"`); the same lines work by hand from the repository
root (`. compare/env.sh` first; `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `SIDECAR_IMAGE` are
exported). `R` is the run folder, where the usage meter and the egress proxy also write their logs.

    R="$COMPARE_WORK/runs/test_of_time/<name>"
    bash sota_agents/remem/prepare.sh --benchmark test_of_time --ids ids.json --out "$R"
    HARBOR_SANDBOX=1 PROXY_SANDBOX_BIND="$DOCKER_BRIDGE_IP" PROXY_SANDBOX_CIDR=172.17.0.0/16 \
    HARBOR_MOUNTS="$(tr '\n' ' ' < "$R/mounts.txt")" \
      bash compare/metering/probe.sh test_of_time <name> "127.0.0.2" \
      "bash $PWD/sota_agents/remem/run.sh --benchmark test_of_time --ids ids.json --out $R"

The sandbox forwards only the endpoint and proxy variables, so `prepare.sh` writes every other
setting (`AGENT_DIR`, `AGENT_VENV`, the model names) to `$R/run.env`, which `run.sh` reads.

## Settings

- `BACKBONE_MODEL` and `SMALL_MODEL` are the names under which the endpoint serves the
  question-answering model and the extraction model.
- `REMEM_EMBEDDING_SERVICE` (host and port of the embedding service, default `127.0.0.1:8900`) and
  `REMEM_RELAY_BIND` (default `127.0.0.2`) are read by `prepare.sh` from the environment in which the
  run is started. Another relay address must also replace the entry of `network.extra_allow` in
  `recipe.yaml`.
- `run.sh` fixes `REMEM_REASONING_EFFORT=medium`, `REMEM_DROP_PARAMS=temperature` and the command
  line; these are not settings.

## Sandbox and gold answers

The run is given the read-only clone, an empty `outputs` tree mounted over the clone's `outputs/`,
and its own output folder. The benchmark folder and the emitted tasks are not mounted, and scoring
happens afterwards on the host. The clone's own copy of the dataset carries the labels: REMem's
runner reads them to print its own score, and that file is the agent's input as released. REMem
executes no model-written code. The network is closed: the benchmark is synthetic and the agent
retrieves only over the facts given with each question.

## State and order

REMem keeps five caches, all relative to the working directory and therefore under the clone's
`outputs/`: two model-reply caches keyed by prompt (extraction and question answering; no flag
bypasses them), an embedding cache keyed by text and shared across questions, the per-sample index,
and the result file of each sample (a sample whose result file exists is skipped unless
`--force_rag` is given). Within one run, an identical prompt or text is answered from these caches.
Across runs they must not be reused: `prepare.sh` refuses a non-empty `outputs` tree, `run.sh`
checks again where the agent runs and passes the three force flags. A run is therefore never
resumed in place. To continue an interrupted run, start a new run on the remaining ids. Runs on
disjoint ids may proceed in parallel, each with its own output folder.

## Checks against silent errors

- The usage log shows both roles: calls of the small model (extraction) and of the backbone model
  (question answering), every one with `reasoning_effort: medium` and none with a temperature.
  `check_effort_on_wire.py`, run by `prepare.sh`, proves the same without a model call.
- `METER_STRIP_KEYS` is not set where the run is started. The usage meter would remove the
  listed request keys before it forwards a call, while its log shows the request as the agent
  sent it; `prepare.sh` refuses a run that has it.
- A cold run makes at least 3 question-answering calls and on the order of 300 extraction calls
  per question. Far fewer calls mean the run answered from a cache; its score is then not a
  measurement.
- `REMEM_DROP_PARAMS` is exactly `temperature`. An inherited value that names `reasoning_effort`
  removes the effort from every request.
- The run's log contains no `Error building BM25 retriever` line (missing `PyStemmer`).
- The process exit status is 0 and every requested id has a result file (`run.sh` lists the ids
  without one and exits 6). Without patch 0006 the run ends with status 1 in the middle of the
  list, and nothing in its output looks like a crash. `score.py` lists the ids without a
  prediction and scores them as wrong.
- Each sample folder under `outputs/tot_semantic/` is named after its dataset row (patch 0004).
- Read the prediction from the result file (`query_solutions[0].predicted_answer`), not from the
  runner's summary line: a run whose extraction failed still prints a summary.
- Scoring is exact match without stripping, the rule of REMem's own evaluation script. On duration
  questions REMem-I often answers with a unit ("3 years" for "3"); such answers count as wrong for
  both agents.
