# FrontierAgent on FrontierScience-Research: deployment notes

## The agent

FrontierAgent is the released scaffold of Apodex 1.1 (https://github.com/ApodexAI/FrontierAgent,
Apache-2.0, paper arXiv:2608.23283). In Agent Team mode a coordinator writes its decomposition of
the problem to a task board, starts sub-agents that search the web, read pages and run code in a
sandbox, runs a final verifier sub-agent, and synthesizes their reports. The agent's paper reports
63.3 on FrontierScience-Research in Agent Team mode and 55.0 in its single-agent mode (its Table 4).
Those scores use Apodex 1.1's own model, whose weights are not released; this recipe runs the
scaffold on the shared backbone.

The agent's FrontierScience-Research file has 60 rows whose `task_id` equals the row index, and the
same 59 distinct `task_group_id` values as the benchmark folder `benchmarks/frontierscience_research`
(one task appears twice). The instance id used everywhere in this repository is that row index; the
agent's runner selects it with `--no-shuffle --offset <id> --limit 1`.

## Patches (apply in this order at the pinned commit)

Each patch adds a switch; with the switch unset the code path is upstream's.

| patch | what it changes | why the backbone or the endpoint needs it | restores upstream |
|---|---|---|---|
| 0001 | `FRONTIERAGENT_OMIT_SAMPLING` (comma list) drops `temperature`, `top_p`, `top_k` and `service_tier` from requests (and any `extra_body` key named in the list) on both client-construction paths of the agent calls; in the page condenser it drops `service_tier`, and the condenser keeps upstream's fixed `temperature: 1.0`; adds an optional search backend through the model provider's own `web_search` tool (`FRONTIERAGENT_SEARCH_BACKEND=provider`, not the paper's setting) | the endpoint serves the backbone at its default temperature only and rejects `top_k` and `service_tier=flex`; a rejected parameter ends the agent loop on its first turn, and a rejected condenser call leaves whole pages uncondensed in the agent's context | leave `FRONTIERAGENT_OMIT_SAMPLING` empty; `FRONTIERAGENT_SEARCH_BACKEND` unset means Serper |
| 0002 | `web_fetch` does not pin the connection to a resolved IP, and `download_file` sends its request through the proxy by host name, when `HTTPS_PROXY`/`HTTP_PROXY` covers the URL | upstream dials the vetted IP directly, which bypasses an operator's logging proxy and its allow and deny rules by host name | no proxy variable set |
| 0003 | the page condenser sends `FRONTIERAGENT_SUMMARY_EFFORT` (unset means `medium`, empty means none) instead of the hard-coded `minimal` | the endpoint refuses `minimal`; every agent in the comparison sends effort medium | `FRONTIERAGENT_SUMMARY_EFFORT=minimal` |
| 0004 | new profile `workflows/agent_team/profiles/gateway_responses.yaml`: upstream's `benchmark.yaml` with `protocol: responses`, the sampling keys removed and `effort: ${FRONTIERAGENT_EFFORT:-medium}` | the endpoint refuses function tools together with reasoning effort on chat completions; the harness supports the Responses protocol natively, so this is a profile and not a source change | `--profile default` (`FA_PROFILE=default`) |
| 0005 | the URL check of `web_fetch` and `download_file` skips local DNS resolution when a proxy carries the request; scheme, credentials, port and literal non-public addresses are still refused | the network sandbox passes TCP only, so there is no DNS inside it; upstream resolves the name before it looks for a proxy and therefore refuses every public URL there, while search (which hands the name to the proxy) works | no proxy variable set |
| 0006 | the judge's "does this model accept reasoning effort" test reduces the model name first: a provider path segment, then any route prefix listed in `FRONTIERAGENT_MODEL_PREFIXES` | upstream strips only `openai/`, so a judge model reached under another name is treated as a classic chat model, the pinned effort `high` is silently dropped and the effort fallback ladder is disabled | `FRONTIERAGENT_MODEL_PREFIXES` unset and a judge name of the form `openai/<model>` or `<model>` |
| 0007 | the judge preflight resolves only the judge model of the benchmark it preflights | upstream resolves every benchmark's pinned judge at once and prints the override warning for the first one, so the log names another benchmark's judge | none needed; the reachability probe is unchanged |
| 0008 | `FRONTIERAGENT_FETCH_DENY_HOSTS` (comma list) is checked before a URL is handed to the Jina reader, including URLs nested behind an `r.jina.ai/` prefix | with the reader on, the egress proxy sees only `CONNECT r.jina.ai:443`, so its deny rule for the host that publishes the benchmark's rubrics cannot apply to what the reader fetches server-side | variable unset |

The second executable line of 0006 reads the endpoint's route prefixes from
`FRONTIERAGENT_MODEL_PREFIXES`. With that variable set to the endpoint's prefix, the prefix is
stripped from every model name that carries it; with model names that carry no prefix it has no effect.

## Operating point

- Agent Team mode (`--pipeline agent_team`): the mode of the published 63.3 (the agent's paper,
  Table 4).
- Open book (`--web`) with Serper search and the Jina reader, the agent's published backends. The
  release marks only OfficeQA and APEX as closed-book, so its FrontierScience score is open book.
  `FRONTIERAGENT_JINA=0`, set when `prepare.sh` runs, leaves the reader key out; every fetch then
  takes the plain HTTP fallback, which is a deviation.
- `--fs-mode`: appends the repository's FrontierScience guide to the coordinator's system prompt
  (find the source paper, answer every sub-question, give exact values). The runner's default is
  off, and the agent's paper does not say which was used; the paper's setting has it on. `FRONTIERAGENT_FS_MODE=0` turns it off.
- Profile values of upstream's benchmark profile: 200 coordinator turns, 100 turns per sub-agent,
  `team_effort: max`, tool timeouts 360 s, request timeout 600 s.
- Reasoning effort medium on every agent call; the page condenser on the small model at effort
  medium; the in-run judge on gpt-5 at effort high.
- One attempt per question, one question per sandbox, `--concurrency 1`.

## Services and data to prepare

1. Clone at the pinned commit, create the Python 3.12 environment from `requirements.lock`, install
   the clone into it, apply the eight patches. An empty `.env` file must exist in the clone (the
   per-run `.env` is bound over it).
2. The agent's dataset. Upstream distributes its benchmark files as a password-protected archive on
   Hugging Face (`apodex/Deep-Research-Benchmarks`); the download command and the password are in
   upstream's `docs/eval.md`. Unpack it so that
   `benchmarks/public/datasets/FrontierScience-Research/standardized_data.jsonl` exists in the clone.
   The file contains the rubrics. Do this before the run, outside the run's sandbox.
3. `SERPER_API_KEY` and `JINA_API_KEY`.
4. The image `python:3.12-slim` for the sandbox.
5. For scoring, the benchmark's materialized instances (`compare` harness) and a judge model
   `gpt-5` on the endpoint.

## How a run is laid out

`python -m compare sota run frontieragent frontierscience_research` does the following for each id,
in a run folder `<run name>.<id>` of its own (called `<dir>` below); `<run name>/` holds a link to
each and is the folder `score` takes. `prepare.sh --benchmark frontierscience_research --ids <one id>
--out <dir>` runs on the host and writes `<dir>/mounts.txt` (the mounts of the sandbox) and
`<dir>/inputs/env.sh` (the settings `run.sh` reads); `run.sh` runs inside the sandbox; afterwards
the runner deletes `<dir>.host/`. The split exists because three things must be in place
before the container starts: the directories bound at `/workspace`, `/outputs` and `/inputs` (the
agent's system prompt names these literal paths in container mode), the per-question tool
environment, and the two files that carry the run's `.env` and the reader key. The agent's answer
is `<dir>/results/trials/<id>/agent/final_answer.txt`; the runner's own verdict (its in-run judge)
is in `<dir>/results/trials/<id>/result.json` and is not the paper's score.

`score.py` applies the benchmark's evaluator (rubric judge on gpt-5 at effort high, success at
7 of 10 points) to those answers, with problem and rubric taken from the benchmark's own instances.
This is the instrument that also grades the coding agent.

Settings are passed with `run --env NAME=VALUE` (or set in the caller's environment): `prepare.sh`
writes them into `<dir>/inputs/env.sh`. They are `FRONTIERAGENT_JINA` (default `1`),
`FRONTIERAGENT_FS_MODE` (`1`), `FRONTIERAGENT_WEB` (`open`), `FRONTIERAGENT_EXTRA_DENY_HOSTS` (unset),
`PROBE_DENY_HUGGINGFACE` (`0`),
`FRONTIERAGENT_JUDGE_MODEL` (the in-run judge; default `JUDGE_MODEL`, else `gpt-5`),
`FRONTIERAGENT_SUMMARY_MODEL` (default `SMALL_MODEL`), `FRONTIERAGENT_MODEL_PREFIXES` (unset),
`FRONTIERAGENT_EFFORT` and `FRONTIERAGENT_SUMMARY_EFFORT` (unset, which means medium),
`FRONTIERAGENT_OMIT_SAMPLING` (`temperature,top_p,top_k,service_tier,reasoning_effort`), `FA_PROFILE`
(`gateway_responses`) and `FA_TIMEOUT` (`11400` seconds). The defaults are the values of the paper's
run.

## Order dependence

None between questions. Nothing is resumed: a run directory that exists is refused, so a repeated
question is a new run in a new directory. Each question gets one attempt: when several answers of an id
are present under `--run`, `score.py` counts the first one written and grades any later one as `extra`,
which is never counted.

## Checks: ways a run goes wrong without failing

- **Calls that bypass the meter.** The profile expands `${OPENAI_BASE_URL}` from the process
  environment, which wins over `.env`. If only `.env` pointed at the meter, the agent would talk to
  the endpoint directly and only the judge would be metered. Check that the usage log contains the
  backbone's calls on the Responses route, the small model's calls and the judge's two calls.
- **The meter behind the proxy.** If `NO_PROXY` lacks the meter's host, the calls go to the egress
  proxy, which refuses them (403); the judge preflight then stops the run before any agent call.
- **Wrong profile.** Without `--profile gateway_responses` the runner uses `benchmark.yaml`: chat
  completions, sampling parameters, no reasoning effort. `results/config.json` records the profile;
  the usage log must show `reasoning_effort: medium` on the backbone's calls.
- **Search silently dead.** Without `SERPER_API_KEY`, `web_search` returns no results and the run
  still finishes with a score. `run.sh` refuses to start; afterwards the egress log must show
  `google.serper.dev`.
- **Reader silently off.** Without `JINA_API_KEY` every fetch falls back to a plain HTTP fetch
  (no JavaScript, many pages blocked). The egress log must show `r.jina.ai`.
- **Fetching dead in the sandbox.** Without patches 0002 and 0005 every `web_fetch` and
  `download_file` call is refused with "cannot resolve <host>" while search works. Look for that
  string in the trajectories.
- **Condenser failing.** If the endpoint rejects a condenser parameter, pages are not condensed and
  input tokens multiply; the usage log shows status-400 rows for the small model.
- **Judge effort dropped.** If the judge's model name carries a route prefix that
  `FRONTIERAGENT_MODEL_PREFIXES` does not list, the in-run judge is sent no reasoning effort. The
  usage log shows the judge call's parameters.
- **No document readers.** `tool_env.json` must exist in the run directory and report
  `matches_upstream_pins: true`; otherwise `read_file` cannot parse PDFs and the agent spends turns
  installing packages.
- **Endpoint content filters.** A 400 from the endpoint is not retried: the affected agent session
  ends (`stopped_by=llm_error`) and the coordinator may submit a forced final answer. Count
  status-400 rows in the usage log and report them beside the score.
- **Rubric leaks.** The benchmark's tasks and rubrics are public, on Hugging Face and on mirrors, and
  the open network reaches them. Scan every trajectory for fetched copies of the benchmark and for
  rubric text in tool outputs; an affected question is removed from the comparison or run again with
  the leaking sites blocked (`FRONTIERAGENT_EXTRA_DENY_HOSTS` adds hosts to the reader's deny list and
  to the agent's search block list; give the same hosts to the egress proxy with `PROBE_EXTRA_DENY`;
  `PROBE_DENY_HUGGINGFACE=1` denies the two Hugging Face hosts at the proxy and in the reader path).
- **Two questions in one sandbox.** The runner writes each question's rubric into
  `results/tasks/<id>/task.toml`, readable by model-written commands. `run.sh` accepts one id.
- **Left-over key file.** `<dir>.host/` holds the reader key. The runner deletes it after the run
  (`after_run: remove_host_dir`); after an interrupted run or a run by hand, check that it is gone.

## What the sandbox does not reproduce of upstream's image

No LibreOffice (`.doc` conversion and LibreOffice-built deliverables degrade), no privilege drop
to a separate tool user (model-written commands can read the environment of the harness process,
which holds the endpoint key; the key can only be spent through the meter and the proxy, and a
request sent through the proxy to the endpoint is visible in the egress log with a non-loopback
client address), and no bubblewrap (the container is the boundary). `curl` and `pdftotext` are
absent from upstream's image as well.
