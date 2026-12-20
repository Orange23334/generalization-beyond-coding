# GSEM on MedAgentsBench: notes

## What the agent is

GSEM (graph-based self-evolving memory) keeps clinical "experiences" in a two-layer graph and
injects retrieved experiences into the prompt of a ReAct-style physician agent. Code:
https://github.com/unname797/gsem, commit `9feffd2ff59010d48e579fc819224647aef6f390`. The repository
ships the memory (1,465 experiences distilled from the training trajectories of another benchmark,
an entity graph, an experience graph, a lexicon) and the agents, but no driver, prompt set or
evaluation code for MedAgentsBench.

`gsem_run.py` assembles the multiple-choice path from GSEM's own parts:

1. retrieval by `GSEMAgent`: `FindStartTwoStage` recalls start experiences with BM25, embedding
   similarity and LLM-extracted entities, and an LLM traverses the graph from several starts;
2. GSEM's experience-injection system prompt (`REACT_WITH_EXPERIENCES_SYSTEM_PROMPT`);
3. GSEM's multiple-choice user prompt ("Final Answer: <option letter>"), one chat completion.

The option letter is parsed from the "Final Answer:" line.

Mode. The memory is used without updates (static mode). GSEM also has a test-time-learning
pipeline (`src/phase3/ttl/online_pipeline.py`): after each case it judges its own answer against the
gold label with an LLM and writes new experiences from that feedback. Run on the evaluation set it
hands the agent every test label, which the coding agent never sees, so the comparison uses the
static mode. Patches 0002 to 0004 repair that pipeline and do not change the static path.

## Patches

Applied in this order. They are not included in the repository (see README.md). Several files have
CRLF line endings, which the patches preserve.

| patch | what it changes | why | switch back |
|---|---|---|---|
| `0001-omit-temperature-and-traversal-max-tokens.patch` | `GSEM_OMIT_TEMPERATURE=1` drops the explicit temperature at the call sites of the answer path (traversal 0.0, entity extraction 0.0, the pipeline's judge and semantic models 0.0, the two answering agents 0.8). `GSEM_TRAVERSAL_MAX_TOKENS` sets the traversal's reply limit (upstream 256). | The backbone rejects any temperature other than its default. A reasoning model spends 256 tokens before its first visible token and returns an empty traversal action. | Both variables unset: upstream behaviour. |
| `0002-omit-temperature-on-the-ttl-path.patch` | The same temperature switch at four constructors of the learning steps (experience extraction, verification, entity and structure extraction). | Without it every learning step fails with a rejected request, the failure is caught and logged, and a "learning" run silently behaves as a static one. | Variable unset. |
| `0003-ttl-retrieval-multi-start-over-the-live-graph.patch` | In the retrieval tool of the test-time-learning pipeline, mirrors the graph as the loop has changed it into the module-level tables the traversal reads. | As released the traversal loads the shipped graph once at import, so nothing the loop learns reaches it. On an unmodified memory the tables equal the import-time ones. Not on the static path. | None. |
| `0004-ttl-retrieval-per-run-embedding-cache.patch` | The same tool takes a `ttl_dir` argument and then keeps its embedding cache in that folder. | The retriever appends a vector for every experience missing from its cache, keyed by experience id only; with the shared cache one learning run serves its vectors to another run's different experiences. Not on the static path. | Omit the argument: upstream behaviour. |
| `0005-explicit-reasoning-effort-medium.patch` | Sends `reasoning_effort` from `GSEM_REASONING_EFFORT` at every chat call site (default medium). | The comparison fixes the effort of both agents at medium and requires it in the usage log. | See 0006. |
| `0006-effort-empty-means-medium.patch` | An empty `GSEM_REASONING_EFFORT` also means medium; the parameter is always sent. | With 0005 alone an empty value sends nothing. | None: remove 0005 and 0006 to send no effort. |

## Operating point

- Static memory, `GSEMAgent` retrieval (the final method of the GSEM paper), five start nodes
  (`--top-k 5`, the default of the release), one answering call.
- `GSEM_TRAVERSAL_MAX_TOKENS=4096`, reasoning effort medium, no temperature.
- A question costs about 15 model calls: the traversal calls plus one entity extraction and one
  answering call.

## Services and data to prepare

- Embedding service: nvidia/NV-Embed-v2 behind an OpenAI-compatible embeddings endpoint on the
  host (`compare/services`), 4,096-d.
- Re-embed the memory, once, on the host. The shipped `src/phase3/retrieval/data/embeddings.jsonl`
  holds 1,024-d vectors of a hosted model. Move it aside and build the retriever once with
  `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` and `EMBEDDING_API_KEY` pointing at the service: GSEM's
  `_ensure_embeddings_built` embeds every experience that has no cached vector and writes the
  file. `check_embedding_cache.py` verifies the result (1,465 vectors of length 4,096).
- Stage the entity graph, once: in the clone, call
  `FindStartTwoStage.setup_data(entity_graph_src="src/phase3/retrieval/graph/entity_graph.json")`.
  It copies the graph to `src/phase3/retrieval/data/entity_graph.json`.
- Environment: Python 3.11 from `requirements.lock`, at `<clone>/.venv` (or `AGENT_VENV`).
- Sandbox: `prepare.sh` writes the mounts (clone and interpreter read-only, run folder writable),
  the gold-free view of the requested instances, and starts the host half of the embedding relay.
  The runner stops it after the run (`after_run: [prepare_stop]`); by hand:
  `prepare.sh --stop --out <dir>`.
- Relay address. The host relay binds `GSEM_RELAY_BIND:GSEM_RELAY_PORT` (default 127.0.0.2:18900),
  and `network.extra_allow` of `recipe.yaml` names the same address and port, so that the egress
  proxy admits the tunnel and no other port of that address. The two must agree: another address or
  port (needed when two runs with a relay share a machine) also has to be written into
  `extra_allow`. Nothing else should listen on the address, which `prepare.sh` checks before it binds.
- Settings. `GSEM_EMBEDDING_SERVICE`, `GSEM_RELAY_BIND` and `GSEM_RELAY_PORT` are read by `prepare.sh` on the host
  from the caller's environment; `GSEM_MODEL` and `GSEM_RESUME` are read by `run.sh` inside the
  sandbox and are passed with `run --env NAME=VALUE`. The runner clears `METER_STRIP_KEYS` for the
  run (the recipe declares no `meter_strip_keys`), and `prepare.sh` refuses when it is set, because
  the usage log would then show an effort the endpoint did not receive.
- Do not use the default API key that the upstream file `src/phase3/retrieval/agent.py` contains;
  the run overrides it through the environment.

## Order dependence

None in static mode: the memory is read-only and instances are independent. A stopped run can be
continued (`GSEM_RESUME=1`), and the 432 instances can be split over several runs of disjoint ids. The
test-time-learning pipeline is order-dependent and is not what this recipe runs.

## Checks against silently wrong runs

1. Embeddings reach the agent. `_embed_one` returns `[]` on any error; the dense channel then
   scores 0.0 for every experience and answers still arrive. `preflight_inside.py` requires a
   4,096-d vector from where the agent runs before any model call; `check_embedding_cache.py`
   requires the cache to have the same dimension (a length mismatch also gives cosine 0.0).
2. The entity graph is in place. Without `data/entity_graph.json` the entity channel is dropped
   with one log line.
3. Effort on the wire. `effort_payload_check.py` posts to a local capture server from the three
   call sites and requires `reasoning_effort: medium` with the variable set and empty. After the
   run, every call in the usage log carries it.
4. Mode. Every `record.json` says `"mode": "static"` (`check_records.py`), and the memory files of
   the clone are unchanged after the run (the clone is mounted read-only in the sandbox).
5. The answer key is not in the sandbox: the run log prints `gold=None` for every instance, and
   `bench/instances.json` holds question, options, dataset and realidx only.
6. Unparsed answers. A reply without an option letter is a record with `final_answer: null`; it
   scores 0 and is counted as `n_unparsed` by the scorer. It is not an error of the run.
7. `NO_PROXY` must cover 127.0.0.1 where the agent runs; otherwise the embedding request is sent
   to the egress proxy as plain HTTP and its body is truncated.
