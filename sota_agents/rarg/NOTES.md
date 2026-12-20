# RARG on BRIGHT: notes

## The agent

RARG (https://github.com/LeqsNaN/RARG, MIT License) is a retrieval agent for reasoning-intensive retrieval.
The model explores the raw corpus with ripgrep through a shell tool, while a dense retriever
(`nvidia/llama-nv-embed-reasoning-3b`) orders the documents that ripgrep traverses, so that matches from more
relevant documents surface first. It answers with a ranked list of ten documents. The variants RARG+ and
RARG++ of the same paper add query-relevant entry-point paragraphs and a re-ranking of matches; both steps are
off in RARG. The recipe pins commit `58ba60e93b868db928c0297e44713da4368a09c5` and applies two patches.

`rarg_run.sh` runs the repository's own wrapper script for one BRIGHT domain; `run.sh` calls it for each
domain the requested instances touch; `build_indices.sh` builds the retrieval index the release does not
ship; `score.py` scores with the benchmark's evaluator.

## Patches

Apply in the listed order with `git apply`.

| patch | what it changes | why | restoring upstream behaviour |
|---|---|---|---|
| `0001-responses-api-adapter` | `scripts/ts_mirror_agent/llm_client.py` sends each model call to the Responses API and wraps the reply in an object with the fields the agent reads (`choices[0].message`, `usage`, `id`). Tool calls become `function_call` items and tool results `function_call_output` items keyed by `call_id`. | The backbone refuses function tools on chat completions (with or without a reasoning parameter), and this agent binds tools on every turn. Upstream also puts a Responses-shaped `reasoning` object into a chat-completions request, which the endpoint rejects. | `RARG_USE_RESPONSES_API=0` (note that `rarg_run.sh` sets it to 1). |
| `0002-activate-local-ripgrep` | Un-comments the line of `activate.sh` that puts `local-tools/ripgrep-14.1.1-x86_64-unknown-linux-musl` on the `PATH`. | Not related to the backbone: the agent needs ripgrep 14.1.1, and the repository documents this folder as the place for it without shipping the binary. | Leave the patch out and provide `rg` 14.1.1 on the `PATH` by other means; `rarg_run.sh` checks that `rg` resolves to the bundled binary. |

One property of patch 0001: its block is inserted directly after the `@dataclass` line that precedes
`class UsageStats`, so the decorator applies to the adapter's first helper class and `UsageStats` is a plain
class. Its fields are class-level defaults that the code only reads and adds to, so behaviour is the same.

## Operating point

The configuration is "RARG" of the RARG paper (Table 3), as set by the repository's wrapper scripts
`scripts/bright/run_ts_mirror_agent_<domain>_no_rerank_nemo_prompt.sh` (robotics:
`..._no_rerank_nemo_prompt_rerun2.sh`): paragraph re-ranking off, match re-ranking off, at most 41 turns with
a forced answer at turn 40, ten retrieved documents, thinking level medium, the retriever's top 10,000
documents as the traversal order. `rarg_run.sh` sets only the endpoint, the model, the paths of this
installation and the model-server port; every other setting stays at the authors' default, and an exported
variable that would override one of them stops the run.

RARG+ (53.4 in the paper) is the strongest configuration, but the module that produces its entry-point
paragraphs (`qr_head_discovery`) is not in the release. Its absence is silent: the call sits inside a
`try` whose handler logs a warning and continues, so a RARG+ wrapper would run to completion with RARG's
behaviour. The recipe therefore runs RARG and checks after each domain that no retrieval result carries
entry-point paragraphs (`rarg_variant_check.json`).

## Services and data to prepare

1. **Environment.** `requirements.lock` (Python 3.12), then `pip install -e <clone>`. RARG's wrapper scripts
   call `<clone>/.venv/bin/python`, so the environment must be at `.venv` inside the clone (a link is fine).
   Install the torch build that matches the GPU driver: a default install can resolve a CUDA build newer than
   the driver, and CUDA initialization then fails.
2. **ripgrep.** Unpack ripgrep 14.1.1 (x86_64, musl build) into
   `<clone>/local-tools/ripgrep-14.1.1-x86_64-unknown-linux-musl/`.
3. **Embedding model.** `nvidia/llama-nv-embed-reasoning-3b` in the Hugging Face cache `HF_HOME` (the recipe
   uses snapshot `4234447befe1cac7cf4e995da8fcf64307c60168`; `RARG_EMBED_MODEL_PATH` overrides). Runs are
   offline.
4. **Corpus and index.** `build_indices.sh` exports the documents of each domain into
   `<clone>/bright_corpus/<domain>` and builds `<clone>/data/indices/bright_llama_nv_reasoning_3b/<domain>`
   with the authors' script (one GPU, batch size 8; 290,789 documents, 3072-dimensional vectors, about 75
   minutes on one A100). It then runs `bright_index_sanity.py`: document counts, paths equal to the corpus files,
   model metadata, unit norms on a sample, and a full scan for zero or non-finite vectors.
5. **GPU in the sandbox.** Each domain run starts RARG's model server, which loads the embedding model on
   GPU 0 (about 7 GB; `rarg_run.sh` requires 14 GB free, `RARG_MIN_FREE_MIB`). Inside the sidecar the
   container needs the GPU: build `image/Dockerfile` as `rarg-run:gpu-env`, the `run_image` of
   `recipe.yaml`, which the runner hands to the sandbox (`RUN_IMAGE` names another image).
6. **Settings.** `prepare.sh` reads `HF_HOME` (or `RARG_HF_HOME`; default
   `$COMPARE_WORK/services/hf_cache`) and `RARG_MODEL` (default `BACKBONE_MODEL`) on the host and writes
   them into `<out>/inputs/env.sh`; export them before `run`, or pass them with `run --env NAME=VALUE`.
   `RARG_MIN_FREE_MIB`, `RARG_EMBED_MODEL_PATH` and `THINKING_LEVEL` are read by `rarg_run.sh` inside the
   sandbox and are not forwarded there, so the defaults apply (14000, the snapshot above, medium).
   `prepare.sh` refuses when `METER_STRIP_KEYS` is set, because the usage log would then show an effort the
   endpoint did not receive. `score.py` and `build_indices.sh` find the benchmark's cached files in
   `$COMPARE_WORK/datasets/bright` (`BRIGHT_SOURCE_CACHE` names another folder).

No shared embedding service and no web access are used; the benchmark's run policy gives this row the
staged corpus only.

## How a run is put together

`prepare.sh` runs on the host. It converts benchmark instance ids (0-422 over the four domains) to RARG's
per-domain query ids, verifies with git that the clone's only changes are the two patches, records the
clone's HEAD and the sha256 of the patched files and of each wrapper script
(`<out>/inputs/provenance_<domain>.json`), writes a gold-free copy of the four query files, and writes
`<out>/mounts.txt`. In the sandbox the clone is mounted read-only, the gold-free query files are mounted
over `data/bright/queries`, and an empty directory is mounted over `.git`: the query files with gold are
tracked, so they could otherwise be read back from the repository history by the agent's shell tool. With
git unavailable there, `rarg_run.sh` checks the mounted files against the host's record instead. `run.sh`
then runs the domains one after another, each with its own model server and a new output folder
`<out>/<domain>`.

`rarg_run.sh` accepts `OPENAI_BASE_URL` only when it points at the usage meter: a loopback address, or
inside the sidecar the private address the meter is bound on (`PROXY_SANDBOX_BIND`).

## Order dependence

None between queries or domains. Queries of a domain run one at a time (`MAX_CONCURRENCY` 1) against one
model server. A domain's output folder must be new: the repository's evaluation script skips queries that
already have a result, so a reused folder would silently skip them, and `rarg_run.sh` refuses an existing
run directory.

## Checks against silent failures

- **A score from an agent that never ran.** On chat completions every call fails with a 400 while the
  harness reports zero errors and nDCG 0.0. The sign is `avg_turns: 0.0` in the summary and
  `turn_count` 0 in `results.jsonl`.
- **A wrong query scored against the right gold.** Instance ids and per-domain query ids overlap in
  0-102. Always convert with `map_ids.py`; `score.py` joins on domain and query id.
- **An index of zero vectors** builds, searches and scores without complaint. Run
  `bright_index_sanity.py` before using an index.
- **RARG+ in name only.** See "Operating point". `rarg_variant_check.json` must show zero results with
  entry-point paragraphs, and `rarg_run.sh` refuses when a `qr_head_discovery` folder appears in the clone.
- **Inherited settings.** A `.env` file in the clone is sourced by `activate.sh`, and exported wrapper
  variables override the authors' defaults; both stop the run.
- **Scope files.** The model server writes scope files under `/tmp/<prefix>/`; stale files from another
  run would be picked up, so `rarg_run.sh` links that folder into the run directory and refuses when it
  already exists.
- **Usage.** Compare the meter's token counts with RARG's own (`usage` in `results.jsonl`); a meter that
  records calls with zero tokens is a fault of the meter, not a free run.
- **Extraction of the ranked list.** RARG's parser drops a leading `-` of a document id and does not
  recognize absolute corpus paths. `score.py` computes nDCG@10 both with RARG's own extraction
  (`score_rarg_extraction`, and the headline of `scores.aggregate.json`) and with these two defects repaired
  (`score`). The paper's results table uses the repaired value; its comparison with RARG's published score
  uses RARG's own extraction. `rarg_reported_ndcg` in the verdicts is 0 by construction, because RARG
  scores itself against gold it is not given.
