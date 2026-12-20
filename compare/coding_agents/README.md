# Coding agents

The comparison system runs a general-purpose coding agent on the task directories of a benchmark through
[Harbor](https://github.com/harbor-framework/harbor). Everything that depends on which coding agent runs
lives in one small adapter per agent:

    compare/coding_agents/codex/adapter.py          Codex CLI, the paper's main configuration
    compare/coding_agents/claude_code/adapter.py    Claude Code, the paper's second configuration

`compare/harness/run_stages.py`, the lost-trial library (`compare/harness/rerun/`) and the audits call an agent
only through its adapter. `compare.coding_agents.get(name)` returns the adapter of a Harbor agent name, and
`compare.coding_agents.detect(trial_dir)` the adapter whose trace files a trial directory holds.

## The adapter members

| member | what it is |
|---|---|
| `NAME` | the Harbor agent name (`harbor run --agent`) |
| `KEY_ENV` | the credential variable the paid stage needs. It is read from the environment and never passed with `--ae`, because Harbor records the agent environment in the job configuration |
| `DEFAULT_VERSION`, `DEFAULT_MODEL`, `DEFAULT_EFFORT` | the paper's settings |
| `web_setting(slug, policy, override=None)` | `("live" or "disabled", reason)` from the benchmark's `run_policy.json`. It fails closed: no policy, no `web_mode`, or an unknown one gives `disabled` |
| `policy_tool_hosts(policy, no_policy_tool_hosts)` | hosts of record services that the run policy lets both sides reach |
| `allowed_hosts(model, base_url=None)` | `(hosts, notes)`: the model host for Harbor's `--allow-agent-host`, derived from the agent's base URL |
| `harbor_args(model, effort, version, web_mode, aks=None, aes=None, ...)` | `(aks, aes, notes)`: the `--ak` and `--ae` values of `harbor run`. A value the caller already passed is never overridden |
| `host_env(base_url=None, environ=None)` | `(env, notes)`: the environment Harbor is started from; `None` means the caller's environment |
| `preflight(harbor_cmd="harbor", env=None)` | `(ok, message)`: what the agent needs from the Harbor installation before the paid stage |
| `read_trial(trial_dir)` | a dictionary with `answer` (what the verifier read from `/workspace/answer.json`), `final_message`, `usage` and `cost_usd` |
| `classify(trial_dir, result=None)` | `("ok" or "infra", reason)`. `infra`: the trial was lost to infrastructure before an answer was delivered (its attempt never happened) and is run again on the same task id. `ok`: the agent's one attempt, which counts as it is, a refusal or a give-up included (`compare/harness/README.md`, item 15, gives the rule) |
| `wrote(trial_dir)` | true if the trial directory holds this agent's trace |

`run_stages.py` renders one `harbor run` command from these:

    harbor run --path <tasks> --agent <NAME> --model <model> --env docker --n-concurrent <n>
               --job-name <task set>__<time> --jobs-dir $COMPARE_WORK/jobs
               --allow-agent-host <host> ... [--ve K=V ...] --ak <k=v> ... [--mounts <json>] [--ae K=V ...]

## The two configurations of the paper, side by side

| | Codex | Claude Code |
|---|---|---|
| Harbor agent | `codex` | `claude-code` |
| agent version | Codex CLI 0.149.1 (`--ak version=0.149.1`) | Claude Code 2.1.319 (`--ak version=2.1.319`) |
| model | `gpt-5.6-sol` (`BACKBONE_MODEL`) | `claude-opus-5-5` |
| reasoning effort | medium (`--ak reasoning_effort=medium`) | medium (`--ak reasoning_effort=medium` and `--ae CLAUDE_CODE_EFFORT_LEVEL=medium`) |
| small model | none | `claude-haiku-5-5` for Claude Code's own small-model steps (`--ae ANTHROPIC_DEFAULT_HAIKU_MODEL=...`); the opus and sonnet aliases point at the main model |
| credential | `OPENAI_API_KEY` | `ANTHROPIC_API_KEY` |
| endpoint | `OPENAI_BASE_URL`; for an endpoint other than api.openai.com also a provider file, `--ak config=<file>` (`codex/provider.example.toml`) | api.anthropic.com, or `--agent-base-url` |
| allowed model host | host of `OPENAI_BASE_URL`, else api.openai.com | host of `--agent-base-url`, else api.anthropic.com; never `OPENAI_BASE_URL` |
| web off (closed benchmark) | `--ak web_search=disabled` | `--ak disallowed_tools=WebSearch,WebFetch` |
| web on (open benchmark) | `--ak web_search=live` | no `disallowed_tools` |
| environment of Harbor | the caller's | a clean one: system variables, `ANTHROPIC_API_KEY`, `PYTHON_DOTENV_DISABLED=1` |
| extra switch | none | `--ae CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1`: after a refusal Claude Code must not continue on another model |
| Harbor patch (`compare/third_party/harbor`) | 0001: a prompt whose quoted length exceeds 125 KB is uploaded as a file and piped to Codex instead of being passed on the command line | 0002: every prompt is delivered as a file on standard input; checked by `preflight` |
| attempts, limits | one attempt; time, CPU and memory limits of the task | the same |
| trace files | `agent/codex.txt`, `agent/sessions/**/rollout-*.jsonl` | `agent/claude-code.txt`, `agent/sessions/projects/-workspace/*.jsonl` and subagent transcripts |
| lost trial (run again: no answer was delivered) | `compare/harness/rerun/lib.py:is_infra` (Codex does not retry an HTTP 429) | `claude_code/infra.py` (Claude Code retries inside the time limit, so a timeout with API retries and no answer is a lost trial) |
| cost | input 10, cached input 1, output 60 USD per million tokens | Anthropic list prices per model, and the paper's convention beside it (`claude_code/cost.py`) |

In both configurations the web switch is the control that matters for a closed benchmark. Both agents'
search tools run on the model provider's servers, so the egress sidecar of the container cannot see them.

`claude_code/second_configuration.json` records the second configuration (versions, models, the
benchmarks, their web setting and the files of instance ids under `claude_code/ids/`).

## What cannot be made identical between the two

1. The agent itself: system prompt, tools and subagents. This is the change under study.
2. The model and its route: tokenizer, context window, the meaning of an effort level, the provider's API.
3. Web tools: the two providers' search backends differ. Claude Code's WebFetch runs from the container and
   summarises a page with the small model, while Codex opens pages on the provider's side. Claude Code
   records search results in its trace and Codex does not, so a leak rule must use the same criterion for
   both (the agent reached the answer), not what happens to be visible.
4. Behaviour at a rate limit: Claude Code retries inside the task's time limit; Codex CLI 0.149.1 ends the
   trial, which is run again when it ended before an answer was delivered.
5. Visible reasoning in traces: reasoning summaries in Codex's rollouts; Claude's thinking text is omitted by
   default.
6. Footprint inside the same container limits: the two command-line tools install different packages and use
   different amounts of memory.
7. Cost structure: one provider charges for cache writes and the other does not, the discounts for cached
   input differ, and web search has a fee. `cost_usd` uses one convention for both (cached input at a tenth
   of the input rate); the list price is reported beside it for Claude Code.
8. Time: live web content and unpinned package layers of an image change between two runs.

## Tools for the Claude Code path

| file | use |
|---|---|
| `claude_code/trace.py` | the one reader of a Claude Code trial |
| `claude_code/cost.py` | cost of trials at list prices and in the paper's convention |
| `claude_code/infra.py` | the fine classification behind `classify` (`ok`, `infra`, `result`, `review`) |
| `claude_code/check_trials.py` | checks finished trials against the pinned settings (version, model, effort, prompt byte-equal to `instruction.md`, no memory file loaded, web tools, no second model) |
| `claude_code/check_task_identity.py` | records and checks Harbor digests and prompt hashes of task directories, to show that two agents ran the same tasks |
| `claude_code/tools/mock_anthropic.py` | a scripted stand-in for the Messages API: a free end-to-end run of the whole path with the real Claude Code binary |
| `claude_code/tools/cap_meter.py` | a forwarding proxy with a hard dollar cap for a first paid test |

A free end-to-end test of the Claude Code path:

    python -m compare.coding_agents.claude_code.tools.mock_anthropic --bind $DOCKER_BRIDGE_IP --port 18765 --log mock_requests.jsonl &
    ANTHROPIC_API_KEY=dummy python -m compare.harness.run_stages --tasks <task set> --agent claude-code \
        --agent-base-url http://$DOCKER_BRIDGE_IP:18765 --extra-allow-host $DOCKER_BRIDGE_IP --only preflight,run

## Adding a third coding agent

1. Harbor needs an installed-agent class for it (Harbor ships classes for many command-line agents).
2. Create `compare/coding_agents/<agent>/adapter.py` with the members above and add the Harbor agent name to
   `ADAPTERS` in `compare/coding_agents/__init__.py`.
3. Decide the web switch first. Find the flag that turns the agent's provider-side search off, check that
   Harbor passes it (Harbor silently drops an agent keyword it does not know), and make `web_setting` fail
   closed.
4. Pin the version, the effort and every model the agent can call by itself in `harbor_args`.
5. If the agent reads settings from the host environment or from a `.env` file, return a clean environment
   from `host_env`.
6. Write `read_trial` and `classify` against one recorded trial of the agent, and add a test next to
   `tests/harness/test_adapters.py` that checks the flags `harbor_args` returns.
7. Run the free stages, then two trials, and read their traces before a full run:

       python -m compare.harness.run_stages --tasks <task set> --agent <agent> --only delivery,oracle,nop,preflight
