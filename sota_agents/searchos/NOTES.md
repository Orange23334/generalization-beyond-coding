# SearchOS on GISA: deployment notes

## The agent

SearchOS (https://github.com/antins-labs/SearchOS, MIT, paper arXiv:2607.15257) casts information
seeking as filling entity-by-attribute tables with cited values. An orchestrator dispatches parallel
sub-agents with free-form search tasks, a shared search state tracks progress, an extraction step
writes sourced records into an evidence graph, and a final step reformats the answer into the
requested table, list, set or item. Its repository reports GISA scores as the best of three runs
per question, for example Table Item F1 76.9, with GLM-5 for the agent roles and Qwen3.5-35B-A3B
for evidence extraction. It ships a 100-question GISA subset (`datasets/GISA/gisa_100.jsonl`); the
paper's 50 questions are drawn from it.

Instance ids in this repository are the benchmark's instance indices: index `i` is line `i` of
SearchOS's `datasets/GISA/gisa.jsonl` (373 lines). SearchOS names its own folders by GISA's id,
which runs from 1 to 400 with gaps; `ids.json` in a run directory records both.

## Patches (apply in this order at the pinned commit)

| patch | what it changes | why the backbone or the endpoint needs it | restores upstream |
|---|---|---|---|
| 0001 | registers an additional search backend, `provider_websearch` (new file `searchos/tools/simple_browser/search/provider_websearch.py`), which sends each query to the model provider's own `web_search` tool | none in the paper's setting, which uses Serper; it exists so that the agent can be given the same search index as a coding agent's built-in search | leave `SF_SEARCH_PROVIDER` at `serper` (what `run.sh` sets) |
| 0002 | `eval/preprocess.py` binds `temperature=0` in the query cleaner and the schema-hint step only when the role's profile sets a temperature | the backbone's endpoint rejects any temperature but its default; upstream's hard-coded bind overrides the profile, so the query cleaner fails three times and the run goes on with it silently disabled, and the schema-hint step gives up and returns no hints | give the profile a temperature |
| 0003 | `searchos/config/models.py` wraps the chat model so that Responses-API content made only of `text` and `reasoning` blocks arrives as a plain string (the blocks are kept in `additional_kwargs`); content with any other block, such as a tool call, is left as it is | the backbone accepts function tools only on the Responses API, where the content is a list of blocks; SearchOS reads `.content` as a string in about 100 places | no switch; the wrapper leaves string content untouched, so it is inert on chat completions |
| 0004 | `searchos/util/token_tracker.py` falls back to `AIMessage.usage_metadata` when the usual usage fields are empty | on the Responses API the fields SearchOS reads are empty, so without the fallback its own token counter reports zero for every call | no switch; the fallback is reached only when the upstream fields are empty |

## Model roles and configuration

No patch sets the models. `searchos_sf_profiles.py` writes `SF_PROFILES`, an ordinary environment
override that SearchOS merges over its builtin profiles:

- `extraction`, `alias_resolver`, `skill_runtime` and `synthesis` run on the small model; these are
  the four roles upstream binds to its small model. `synthesis` is bound but the eval runner never
  calls it. The other seven roles (`orchestrator`, `sub_agent`, `judge`, `reformat`,
  `skill_router`, `skill_evolver`, `post_mortem`) run on the backbone.
- Every profile: provider `openai_compatible`, the usage meter as `api_base`, `OPENAI_API_KEY` as
  the key variable, `temperature: null`, `thinking_style: none`, `use_responses_api: true`,
  `reasoning_effort: medium`, upstream's own `max_tokens`, `rpm` and `tpm`.
- The generator derives the small-model set from the clone in two ways and refuses if they
  disagree; `run.sh` re-derives the map inside the sandbox through SearchOS's live settings and
  refuses if it differs from the map recorded before the run (`inputs/role_map.json`).

## Operating point

- Upstream's eval runner, `python -m eval.run --benchmark gisa --concurrency 1`, all questions of a
  run in one sandbox, in the order given.
- Search through Serper and page fetching through the Jina reader, SearchOS's defaults. The paper's
  run used the reader without a key.
- `--no-column-hints`. Upstream's default shows five rows of the gold table to a model and appends
  per-column format hints to the agent's task. With the flag the agent sees no gold; a published
  score obtained with the default had that help.
- One attempt per question (the published scores are the best of three).
- Two models, as in the agent's paper, mapped to the comparison's backbone and small model.

## Services and data to prepare

1. Clone at the pinned commit, create the Python 3.14 environment from `requirements.lock`, install
   the clone into it, apply the four patches.
2. Build the sandbox image: `docker build -t searchos-sandbox:py312-chromium-pw1.63.0
   sota_agents/searchos/sandbox_image`. Its Chromium must match the environment's Playwright
   (1.63.0).
3. `SERPER_API_KEY`. No dataset download: the questions are in the clone.
4. For scoring: the emitted GISA tasks of the `compare` harness (their `tests/gold.json` holds the
   gold tables) and a Python with pandas.

## How a run is laid out

`python -m compare sota run searchos gisa` calls the two scripts in turn; `<dir>` is the run folder
`$COMPARE_WORK/runs/gisa/<run name>`. `prepare.sh --benchmark gisa --ids <ids.json> --out <dir>` runs
on the host: it maps instance indices to GISA ids, writes the sanitised question file and empty gold stubs, records the role map, copies the
skill library and writes the mount list (`<dir>/mounts.txt`), which masks `datasets/`, `.git`, `eval_results/` and `.env`
of the clone. `run.sh` runs inside the sandbox, which the runner starts on the image named by
`run_image` in `recipe.yaml` with exactly the mounts of that list. Each finished question has
`<dir>/out/<GISA id>/eval_result.json`; the delivered answer is `reformatted.md`, or `raw_answer.md`
when the reformat step produced nothing.

`score.py` applies the benchmark's official scorer to that text against the gold of the emitted
task, and reports the published metric of the question's answer type (table: Table Item F1, set:
Set F1, list: List Content F1, item: Item EM). `--with-repo-scorer` adds the value of SearchOS's own
repository scorer as a second reading.

Settings are passed with `run --env NAME=VALUE` (or set in the caller's environment); `prepare.sh`
writes them into `<dir>/inputs/env.sh`. They are `SEARCHOS_BACKBONE` (default `BACKBONE_MODEL`),
`SEARCHOS_SMALL_BACKBONE` (`SMALL_MODEL`), `SEARCHOS_REASONING_EFFORT` (`medium`),
`SEARCHOS_SEARCH_PROVIDER` (`serper`), `SEARCHOS_JINA_KEY` (`none`; `use` needs `JINA_API_KEY`
inside the sandbox, which the sandbox does not forward) and `SEARCHOS_METER_HOSTS` (unset; further
host names under which the usage meter may be addressed). The defaults are the paper's settings.

## Order dependence

The questions of a run share one page cache (`<dir>/page_cache`) and one copy of the skill library,
and run one after the other. Skill mining at the end of a session is off by default, so the
library copy does not change during a run. SearchOS's eval runner resumes: a question whose
`eval_result.json` exists in the output folder is skipped, which is why `run.sh` refuses an existing
output folder.

## Checks: ways a run goes wrong without failing

- **Gold inside the sandbox.** The clone carries the answers in `datasets/GISA/answer/`, inline in
  every line of `gisa.jsonl`, in the annotator traces, and in `.git`. `run.sh` checks that none of
  these is visible, that no packfile or git object is readable under the clone, and that the
  question file has no `answer` field. GISA is also published on Hugging Face, which the open
  network reaches, as the coding agent's network does: scan the traces for fetched answers
  (`compare/harness/tools/leakcheck_gisa.py`), and block hosts for a run again with
  `PROBE_EXTRA_DENY` / `PROBE_DENY_HUGGINGFACE=1` (`compare/metering/README.md`, "Blocking hosts").
- **Search backend picked by accident.** With `SF_SEARCH_PROVIDER` unset SearchOS infers Serper,
  then Tavily, from whichever key is present. `run.sh` sets it and refuses a Tavily key in a Serper
  run.
- **A search that returns nothing.** The `provider_websearch` backend reads `OPENAI_BASE_URL`, not
  the profile's `api_base`. With only the latter set every search fails as a connection error, the
  explore loop logs a warning per query and continues with zero results.
- **Profile keys in camelCase.** `SF_PROFILES` must use snake_case keys; a camelCase key is added
  beside the default instead of replacing it and silently does nothing.
- **Query cleaner disabled.** Without patch 0002 a rejected temperature disables the query cleaner
  after three attempts, with no trace in the summary.
- **Content arriving as a list.** Without patch 0003 the skill router fails on `.strip()`, is
  caught, and keeps the whole skill catalog; the evidence extractor stringifies the block list and
  finds no evidence (`new_evidence_count=0` on every wave). Verify on real traffic: responses come
  back as a `reasoning` block followed by a `text` block.
- **Token counter at zero.** Compare `token_usage.llm_calls` in each `eval_result.json` with the
  usage meter; a zero there is a metering fault, not a free run.
- **Effort and models.** Every metered call must carry reasoning effort medium and one of the two
  models; `role_map_in_sandbox.json` is what the sandbox resolved.
- **Rate-limited page fetches.** The Jina reader returns `HTTP 429: ...` as the page, and that text
  becomes evidence. Check `jina_api_calls` and look for 429 pages before trusting a large run.
- **Questions cut off by the clock.** SearchOS stops a question when its wall-clock budget
  (1,800 s) is spent, and time spent waiting on a rate-limited model endpoint counts. Look for
  `force_stop` with `budget_exhausted` in `session/trajectory.jsonl`.
- **Directories of questions that never ran.** The eval runner creates every question's folder
  before it starts the first one. Only `eval_result.json` marks a finished question.
- **The run's own scores.** Inside the sandbox the gold stubs are empty, so each `eval_result.json`
  carries an `EmptyDataError` and no usable metrics. That is expected; use `score.py`.
- **Browser-backed access skills.** SearchOS's skill worker limits its address space to 1.5 GB,
  under which Chromium does not start on Linux; such a skill fails with "Connection closed while
  reading from the driver". This is upstream behaviour and is not patched. Without the `[access]`
  extras in the environment, access skills fail earlier, on import.
- **Blocked sources.** Some sites answer with a CAPTCHA page. Both agents of a comparison face
  this; record it instead of retrying it away.
