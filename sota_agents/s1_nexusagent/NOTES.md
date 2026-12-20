# S1-NexusAgent: deployment notes

## What the agent is

S1-NexusAgent (https://github.com/CASIA-LM/S1-NexusAgent, Apache-2.0) is a hierarchical Plan-and-CodeAct
agent for scientific questions. A LangGraph workflow recognises the intent, lets a model pick tools from a
registry of 101 scientific tools, and has a planner dispatch sub-tasks to an executor that writes Python
calling those tools; the code runs in a Jupyter sandbox, and a report node writes the answer. Web search is
always among the offered tools. The paper compares it with Codex on Biomni-Eval1, ChemBench and MatSciBench.

This recipe pins commit `be56be5e22b2ca1f4e28011bd81a8e55796b4b73`. Upstream ships an interactive client,
not a batch harness, so `s1_nexusagent_run.py` builds the graph (`workflow.graph.get_enhanced_science_graph`)
and streams it once per question. The patch files in `patches/` are diffs against that commit; their context
lines are upstream code under the Apache License 2.0.

The agent's README lists embedding-based tool retrieval. The retrieval that the graph runs is a chat-model
call that picks tools by name; the vector store is constructed and never queried. No embedding service is
needed: `EMBEDDING_API_KEY` only has to be a non-empty string.

## Patches

Apply in the order of `recipe.yaml`. `0006` carries the complete diff of `workflow/tools/normal.py`
(search backend and exclusion), `0007` builds on it, and `0004`, `0005`, `0010` build on `0001` and `0002`,
so a subset or another order does not apply. After applying, six files differ from the pin:
`workflow/__init__.py`, `workflow/codeact_remote.py`, `workflow/nodes/execute.py`, `workflow/nodes/models.py`,
`workflow/tools/normal.py`, `workflow/utils/minio_utils.py`.

| patch | what it changes | why | switch that restores upstream |
|---|---|---|---|
| 0001 backbone-shim | The nine node models are built through one helper that uses `ChatOpenAI` on the Responses API and drops `temperature`. | Upstream's `ChatDeepSeek` posts to chat completions, where the backbone refuses function tools together with reasoning effort; the planner's structured output and the executor's tool binding both need them. The backbone also rejects any `temperature` other than its default, and upstream sets 0.0 to 0.6 by role. | `NEXUS_USE_RESPONSES_API=0` |
| 0002 process-wide-backbone-shim | `workflow/__init__.py` replaces `ChatOpenAI` and `ChatDeepSeek` process-wide with subclasses that drop `temperature`, use the Responses API, and turn all-text content lists back into strings. | Seven modules build their own client and bypass the helper of 0001; on the Responses API the reply content is a list of blocks, which upstream code reads as a string in 64 places. Lists that contain a tool call are left as they are. | `NEXUS_USE_RESPONSES_API=0` |
| 0003 minio-optional | `upload_content_to_minio` returns an empty URL when no MinIO is configured. | Upstream raises inside the report node after the report is written; only the hosted-file URL of the interactive client is lost. | set `MINIO_URL` |
| 0004 stop-executor-reply-at-execute | The executor model's reply is cut at the first `</execute>` that closes an `<execute>`. | The executor protocol allows one `<execute>` or one `<solution>` per reply. The backbone often writes the code, a predicted result and a solution in one reply, and the parser then accepts the solution without running the code; the endpoint refuses a `stop` sequence for this model. | `S1_STOP_AT_EXECUTE=0` |
| 0005 reasoning-effort-medium | Both shimmed clients send reasoning effort; unset means `medium`, an explicitly empty value omits the field. | The comparison fixes the effort of both agents at medium. | `S1_REASONING_EFFORT=` (empty) |
| 0006 search-exclude-huggingface | `web_search` gets a second backend (the model provider's own web search through the Responses API, with an optional domain allowlist `SEARCH_ALLOWED_DOMAINS`), and the Tavily request excludes `https://huggingface.co`. | The exclusion is upstream's own: it is written in a Biomni search tool that the registry never imports, because the benchmark's reference answers are a Hugging Face file. The provider backend exists for runs without a Tavily key. | `S1_SEARCH_EXCLUDE_DOMAINS=` (empty) removes the exclusion; `NEXUS_UPSTREAM_SEARCH=1` selects Tavily |
| 0007 upstream-search-flag-zero-means-off | `NEXUS_UPSTREAM_SEARCH` is read as a boolean flag: unset, empty, `0`, `false`, `no`, `off` select the provider backend, anything else Tavily. | A plain truth test of the environment string (patch 0006's line) reads `0` as true and selects Tavily. | none needed; `1` selects Tavily either way |
| 0008 sandbox-timeouts-kernel-recovery | Sandbox cells are sent with an execution timeout (`S1_SANDBOX_EXEC_TIMEOUT`, default 300 s) and a longer client timeout (`S1_SANDBOX_HTTP_TIMEOUT`, default 360 s); after a kernel failure, a timeout, a reply without data or a transport error the Jupyter session is re-created under the same id; a cell that did not run is reported to the agent as "did not run, result unknown" instead of "check your code". | Upstream sends no timeout, so the image's 30 s default and the client's 60 s default apply, while the agent's tools make REST calls of 30 to 90 s. The expiry comes back as an empty `KernelError`, later cells queue behind the abandoned one, and the agent then answers from memory. | `S1_SANDBOX_EXEC_TIMEOUT=0` omits the field (the image's 30 s) |
| 0009 flatten-tool-call-content-in-execute-result | The execute node flattens list content before joining it into the subtask result. | Under 0001 an assistant turn that made a tool call keeps a list content, and the join raises a `TypeError`; the record ends without an answer. A defect of the adaptation, not of upstream. | none (no effect on upstream's string content) |
| 0010 executor-supervisor-timeout-600s | The executor, supervisor and reflection clients wait 600 s instead of 30 s. | Upstream's backbone streams, so 30 s is an idle limit it never reaches. The reasoning backbone sends nothing until generation ends, so 30 s becomes a cap on the whole call and abandons calls that are still generating. | edit the three `timeout=` arguments back to 30 |

The provider-search backend of patch 0006 takes its model from `SEARCH_MODEL`, and when that is unset from
`BACKBONE_MODEL` (default `gpt-5.6-sol`). `run.sh` always sets `SEARCH_MODEL`, and the default search is
Tavily, so this fallback is not reached.

## Operating point

The agent's paper reports its results with another backbone and does not state batch settings (question
budget, sandbox limits, concurrency); its repository has no benchmark harness. The settings of the paper's
comparison are therefore listed here and in `recipe.yaml: operating_point`.

- One question at a time, each in a fresh jail; graph recursion limit 200; no checkpointer, so no state
  passes between questions.
- Question budget: 3600 s on Biomni-Eval1 and MatSciBench, 1800 s on ChemBench.
- Search: Tavily (`NEXUS_UPSTREAM_SEARCH=1`), which is the search tool the released registry binds.
- Sandbox limits 300 s (cell), 360 s (client), 60 s (session calls); model client timeout 600 s.
- Reasoning effort medium on every call; all model roles on the backbone model.
- The question is the task instruction the coding agent receives, followed by one sentence asking for a
  final line `ANSWER: <answer>` (`build_questions.py`). The instruction asks for the answer in
  `/workspace/answer.json`; the runner collects that file from the sandbox after each question.

The agent runs under the task's environment and network setting (the metering layer enforces the network;
`recipe.yaml: network`). The three benchmarks are open-web benchmarks, and on each of them the network is the
metering layer's open mode (every host allowed and logged, nothing refused), the network of the coding agent's
task:

- Biomni-Eval1: the benchmark's official setting, the same as the coding agent's: the open network, and
  Biomni's E1 data lake mounted read-only in the sandbox at `/data/biomni_data/data_lake`, where
  model-written code runs. The question is the prompt of the coding agent's task set of that setting, which
  names the data lake and the open web.
- ChemBench and MatSciBench: the open network.

To refuse hosts, for example hosts that serve copies of a benchmark or its solution manuals
(`compare/harness/tools/deny_hosts.txt`), set `PROBE_EXTRA_DENY` (comma-separated) in the caller's
environment, and `PROBE_DENY_HUGGINGFACE=1` for `huggingface.co` and `hf.co` (`compare/metering/README.md`,
"Blocking hosts"); the runner adds the recipe's own `network.deny` (empty) to them. To keep the same hosts out of Tavily's
results, also set `S1_SEARCH_EXCLUDE_DOMAINS` and `S1_SEARCH_EXCLUDE_IN_SANDBOX=1`.

## Services and data to prepare

1. `python -m compare sota setup s1_nexusagent`: clone at the pin, Python 3.14 environment from
   `requirements.lock`, patches. Nine packages the agent needs to start are missing from upstream's
   `requirements.txt` (jinja2, fastapi, minio, crawl4ai, chemistry-tools, mathematical, tabulate, cawdrey,
   pymatgen); the lock file contains them.
2. Sandbox image: `docker pull ghcr.io/agent-infra/sandbox:latest` (about 3.6 GB compressed; the paper's
   setting uses version 1.11.0). `run.sh` never pulls.
3. Tool layer: `bash sandbox_site/build_sandbox_site.sh`. The executor's code does
   `from workflow.tools.<module> import ...` inside the sandbox, so the sandbox needs the agent's `workflow/`
   package and its dependencies for the image's Python 3.10. The script installs them with `pip --target`
   inside a throwaway container of the image; `sitecustomize.py` puts them on the path of the Jupyter kernel
   only. Then check the import and write the marker that `run.sh` requires:

       docker run -d --name s1-site-check -e PYTHONPATH=/opt/s1-site/boot \
           -e DEEPSEEK_API_KEY=dummy -e EMBEDDING_API_KEY=dummy -e OPENAI_API_KEY=dummy \
           -v "$AGENT_DIR/workflow:/opt/s1/workflow:ro" -v "$S1_SANDBOX_SITE:/opt/s1-site:ro" \
           ghcr.io/agent-infra/sandbox:latest
       docker exec -u gem -w /home/gem s1-site-check /usr/bin/python3.10 -c \
           "from workflow.tools import tools; print('s1-tools-ok', len(tools))"     # expect 101
       docker rm -f s1-site-check && touch "$S1_SANDBOX_SITE/py310/.complete"

4. Sidecar image: Harbor's egress-control sidecar, built by the patched Harbor of this repository. Set
   `SIDECAR_IMAGE` to its name (`compare/metering/README.md`); it has no default.
5. Keys: `TAVILY_API_KEY` (search), `MP_API_KEY` (optional; the ten Materials Project tools fail closed
   without it and need `api.materialsproject.org` in the allowlist). Self-hosted endpoints of single biology
   tools (EVO2, ESM3, mass spectrometry) are left unset.
6. The metered environment must listen on the Docker bridge as well. `python -m compare sota run` does
   this for a recipe with `sandbox: own`: it starts `probe.sh` with `PROXY_SANDBOX_BIND=$DOCKER_BRIDGE_IP`
   and `PROXY_SANDBOX_CIDR=<bridge network>`. The jail's allowlist holds exactly two entries, the meter and
   the proxy as `IP:PORT`.
7. `build_questions.py` needs an interpreter that can load the benchmark folder (`COMPARE_PYTHON`, default
   `python3`; pandas and pyarrow for the dataset adapters) and the benchmark data materialized.
8. Biomni-Eval1 only. The E1 data lake: `python benchmarks/biomni_eval1/tools/biomni_lake.py download
   $BIOMNI_LAKE_DIR` (about 15 GB; default `$COMPARE_WORK/datasets/biomni_data_lake`), readable by every
   user (`chmod -R o+rX`), because the sandbox runs as its own user. The task set of the official setting,
   whose prompts are the questions: emit the benchmark with `--prompt-form v1` and run
   `benchmarks/biomni_eval1/tools/make_datalake_tasks.py` (`benchmarks/biomni_eval1/README.md`); `run.sh`
   reads `$COMPARE_WORK/tasks/biomni_eval1_datalake` (`S1_BIOMNI_TASKS`). `run.sh` refuses when the data lake
   is incomplete, when the task set is missing, or when a question does not name the data lake.

## Settings `run.sh` reads

Set them in the caller's environment, or with `run --env NAME=VALUE`. The defaults are the paper's
settings.

| variable | default | meaning |
|---|---|---|
| `SIDECAR_IMAGE` | none, required | the egress-control sidecar image |
| `S1_SANDBOX_IMAGE` | `ghcr.io/agent-infra/sandbox:latest` | the sandbox image, also the runner's image |
| `S1_SANDBOX_SITE` | `$COMPARE_WORK/services/s1_nexusagent/sandbox-site` | the built tool layer |
| `GOST_CONFIG` | `compare/metering/harbor_gost_nosniff.yaml` | the sidecar's gost configuration |
| `S1_PYTHON_HOME` | computed from `$AGENT_VENV/bin/python` | the interpreter installation mounted into the runner |
| `COMPARE_PYTHON` | `python3` | the interpreter that builds the question file |
| `NEXUS_UPSTREAM_SEARCH` | `1` | `1` Tavily, `0` the model provider's web search |
| `S1_SEARCH_EXCLUDE_DOMAINS`, `S1_SEARCH_EXCLUDE_IN_SANDBOX` | unset, `0` | Tavily's exclude list and whether it reaches the sandbox |
| `S1_SANDBOX_EXEC_TIMEOUT`, `S1_SANDBOX_HTTP_TIMEOUT`, `S1_SANDBOX_SESSION_TIMEOUT` | `300`, `360`, `60` | sandbox limits in seconds |
| `TAVILY_API_KEY`, `MP_API_KEY` | none | search key (required for Tavily); Materials Project key (optional) |
| `BIOMNI_LAKE_DIR` | `$COMPARE_WORK/datasets/biomni_data_lake` | biomni_eval1: the E1 data lake, mounted read-only at `/data/biomni_data/data_lake` |
| `S1_BIOMNI_TASKS` | `$COMPARE_WORK/tasks/biomni_eval1_datalake` | biomni_eval1: the coding agent's task set of the official setting, whose prompts are the questions |

`run.sh` itself takes `--timeout S` (the question budget), `--questions <file>`, `--verify-only` and
`--dry-run` when it is started by hand inside a metered environment.

## What is order-dependent

Nothing between questions: each one gets fresh containers, the checkout is mounted read-only, and the runner
masks the agent's log file with an empty one. A question whose record has `status: ok` is skipped, so a run
can be continued. Inside one jail the runner processes one question at a time, because the answer file and
the sandbox are shared within the jail.

## Checks to make (ways a run goes silently wrong)

- **Patched files.** Rebuild the six files from the pin plus the series and compare them with the checkout
  before a run; a per-patch reverse check does not detect a missing or doubled hunk of `normal.py`.
- **Route.** `NEXUS_USE_RESPONSES_API` must not be `0`: on chat completions every tool-binding call fails.
- **Effort.** Every metered call must carry reasoning effort medium (the meter records the request
  parameters). The first question prints `s1-tools-ok 101 medium` from inside the sandbox.
- **Tool layer.** Without the mounted layer every `from workflow.tools...` in executed code fails and the
  agent runs without its tools; without the `pymed` package its PubMed tool fails. The record's
  `candidate_tools` and `exec_events` show which tools were offered and called.
- **Search that is dead without an error.** A missing key, a key over its quota (HTTP 432 from Tavily) or a
  proxy that does not admit `api.tavily.com` all return an error string into the agent's context; the run
  continues and answers from memory. Search the records for `432 Client Error`, `Search unavailable` and
  `Search exception` before using a batch, and check the key before starting one.
- **Search flag.** `NEXUS_UPSTREAM_SEARCH=0` selects the provider backend only with patch 0007 applied;
  `run.sh` prints the resolved mode and stamps it into every record (`upstream_search_mode`).
- **Exclude list.** `S1_SEARCH_EXCLUDE_DOMAINS` set on the host changes Tavily's request only with
  `S1_SEARCH_EXCLUDE_IN_SANDBOX=1`, because search runs in the sandbox; otherwise the default exclusion
  (`https://huggingface.co`) applies.
- **Sandbox limits.** An empty `KernelError` on cells longer than 30 s means patch 0008 or its settings are
  not in force; each record carries `sandbox_exec_timeout_env`, `sandbox_http_timeout_env`,
  `sandbox_session_timeout_env`.
- **Killed model calls.** `LLM Invocation Error: Request timed out` in `exec_events` means the 30 s client
  timeout is back (patch 0010).
- **Tool-call crash.** `TypeError: sequence item 0: expected str instance, list found` means patch 0009 is
  missing.
- **Scaffold.** `nodes_missing` must be empty and `status` must be `ok`; a record that did not reach the
  planner or the executor is not a result of this agent. The runner writes a record for every question,
  failures included, and exits non-zero when one is not `ok`.
- **Answer channel.** `answer_json_status` should be `ok`. When it is `absent` the answer-file score is 0
  although the report may state the answer (see Scoring).
- **Gold isolation.** The question file with reference answers must stay outside the run directory, which
  the runner container mounts read-write; `run.sh` builds it in `<out>.stage` and refuses otherwise.
  `run.sh --verify-only` checks from inside both containers what is reachable and visible, without a model
  call.
- **Meter bypass.** In the egress log the model endpoint's host must appear only for the meter's own
  loopback client; an entry from a bridge client is a call around the meter.
- **Leaks through search.** With web search the agent can reach copies of the benchmark and solution
  manuals; a blocklist hides one address of the data, not the data. Read the traces and the egress log of
  every run, and remove a question from the comparison when its trace reached a leaked answer.
- **Leftover containers.** After an interrupted run, `logs/containers.log` lists the sidecar and sandbox ids
  of every question; remove what is left by id.

## Scoring

`score.py` reads each answer as the paper does, from the answer file or else from the final message, and
grades it through the benchmark's own evaluator (`benchmarks/<slug>/evaluator.py`), with the reference answer
taken from the benchmark folder and never from the record. All three evaluators are deterministic. A record
with an answer file (`answer_json`, the file the question asks for) is graded on that file. A record without
one is graded on the answer line of its report (`[ANSWER]...[/ANSWER]`, else `ANSWER: ...`). `read_from`
names the reading of each row; `answer_file_score` and `final_message_score` give both readings. A report
written as prose, with no answer line, has no reading under this rule and scores the evaluator's zero; read
such reports by hand before using a score.
