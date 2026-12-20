# Metering, egress control and post-run gates

Every run of a purpose-built (SOTA) agent goes through this layer. It puts one usage meter and one
logging proxy between the agent and the outside world, so that for each run there is a uniform
record of what the agent spent and what it reached, and so that the agent runs under the same
network rule as the coding agent. The layer uses the Python standard library and bash only; the
sidecar mode additionally needs Docker.

```
agent command ──HTTP──> usage_meter.py ──CONNECT──> egress_proxy.py ──> model endpoint
       │                  usage.jsonl, bodies.jsonl        egress.jsonl, egress.policy.jsonl
       └──HTTP(S)_PROXY──────────────────────────────────> egress_proxy.py ──> allowed hosts only
```

## Modules

| file | what it does |
|---|---|
| `probe.sh` | The wrapper every agent recipe uses: starts the proxy and the meter on free ports, runs one command inside them, prints the usage summary and the hosts reached. |
| `run_env.sh` | Sourced by `probe.sh`: reads the benchmark's `web_mode` and `tool_hosts` from `benchmarks/<slug>/run_policy.json`, sets `SEARCH_ALLOWED_DOMAINS`, selects a search key from a numbered pool. Makes no network call. |
| `usage_meter.py` | Pass-through HTTP proxy in front of the model endpoint. One JSONL record per call (tokens, model, reasoning effort, status, latency); waits out HTTP 429; keeps a copy of request and response bodies; `--summary` prints calls, tokens and cost. |
| `egress_proxy.py` | Allowlisting CONNECT proxy. Logs every attempt, allowed or refused, and writes the resolved policy before it accepts the first connection. |
| `harbor_sandbox.sh`, `harbor_gost_nosniff.yaml` | The sidecar mode: runs the command in a container that shares the network namespace of Harbor's egress-control sidecar. |
| `gates.py` | Post-run checks: `alignment` (same questions, matched by gold value), `backbone` (the expected model is the only model in the log), `scaffold` (the agent's own stages ran), `network` (egress log and policy record against the run policy), `metric` (rescoring raw outputs with our tolerance). |
| `cost_gate.py`, `prices.example.json` | Projects the cost of a full run from a one-instance probe and refuses above a budget. |
| `patch_guard.sh` | Sourced by run scripts: verifies that a clone is the pinned commit plus the recipe's patches (`patch_reconstruct`), fingerprints mounted trees during a run (`guard_*`), counts the items a resumed run really paid for (`paid_*`). |
| `build_questions.py` | Builds the agent's input file with the same prompt body as the coding agent's task. |
| `extract_answers.py` | Optional separate stage that extracts a final answer from a free-text report (an `ANSWER:` line first, a model call only without one). |
| `tools/serial_queue.sh` | Optional: runs queued jobs one at a time (for an endpoint with a shared rate limit). |
| `tools/pick_search_key.sh` | Optional: probes a numbered pool `TAVILY_API_KEY_1..N` and prints the index of the first key that answers. |
| `tools/disk_sentinel.sh` | Optional: stops listed runs before a disk fills up. |

## `probe.sh`: the contract

```
compare/metering/probe.sh <slug> <run-name> "<extra hosts | ALL | ''>" '<command>'
```

- `<slug>`: a folder under `benchmarks/`; its `run_policy.json` supplies `web_mode` and `tool_hosts`.
- `<run-name>`: the run folder is `$COMPARE_WORK/runs/<slug>/<run-name>/`.
- third argument: more allowed hosts (comma-separated; `host` admits every port, `host:port` that
  port only), or `ALL`, the open mode: allow everything, log everything, refuse nothing beyond the
  deny options below. On an `open_web` benchmark this is the network of the coding agent's task,
  whose `public` container refuses nothing. Or the empty string.
- `<command>`: one string, run with `bash -c`. The exit status of `probe.sh` is the command's.

Read from the environment, never from a file:

| variable | meaning |
|---|---|
| `OPENAI_BASE_URL` | required: the upstream model endpoint (any OpenAI-compatible endpoint). The meter forwards to its scheme and host; the proxy admits that host for the meter only. |
| `OPENAI_API_KEY` and the keys the command needs | passed through to the command unchanged (`TAVILY_API_KEY`, `SERPER_API_KEY`, `JINA_API_KEY`, ...). |
| `COMPARE_WORK` | work root, default `./work` (see `compare/env.sh`). |
| `OPENAI_BASE_PATH` | optional: the path appended to the meter address. Default: the path of the upstream `OPENAI_BASE_URL` (empty when it has none, `/v1` for `https://host/v1`). |
| `PROBE_EXTRA_DENY` | optional: hosts the proxy refuses, comma-separated, checked before every allow (`ALL` included). Default: none. |
| `PROBE_DENY_HUGGINGFACE` | optional: `1` makes the proxy also refuse `huggingface.co` and `hf.co`, where the benchmarks' own data is hosted. Default `0`. |
| `PROXY_SANDBOX_BIND`, `PROXY_SANDBOX_CIDR` | optional: also listen on this address (normally `$DOCKER_BRIDGE_IP`) for clients of this network (normally the Docker bridge network), for agents that start containers of their own. Required with `HARBOR_SANDBOX=1`. |
| `HARBOR_SANDBOX=1`, `HARBOR_MOUNTS`, `SIDECAR_IMAGE`, `RUN_IMAGE` | optional: the sidecar mode, see below. |
| `TAVILY_KEY_INDEX`, `TAVILY_API_KEY_1..N` | optional: a numbered pool of search keys and the index to use (default 1). |
| `METER_*` | optional switches of the meter, see "Endpoint configuration". |

Exported to the command:

| variable | value |
|---|---|
| `METER` | `http://127.0.0.1:<meter port>`; in the sidecar mode `http://$PROXY_SANDBOX_BIND:<meter port>`. |
| `OPENAI_BASE_URL` | `$METER$OPENAI_BASE_PATH`: every model call of the command goes through the meter. An agent that takes the endpoint under another name is given this value under that name by its recipe. |
| `OPENAI_BASE_PATH` | the path component described above. |
| `HTTPS_PROXY`, `HTTP_PROXY` | the egress proxy. |
| `NO_PROXY` | `localhost,127.0.0.1` (plus `$PROXY_SANDBOX_BIND` in the sidecar mode), so that calls to the meter are not sent to the proxy. |
| `PROBE_DIR` | the run folder. |
| `SEARCH_ALLOWED_DOMAINS` | from the run policy: empty for `open_web` (unrestricted), the `tool_hosts` list for a closed benchmark that grants hosts, `invalid.localdomain` (matches nothing) for a closed benchmark that grants none. |
| `HARBOR_FORWARD_SEARCH_CREDS` | `1` when the run policy opens the web (`open_web`, `ALL`, or granted `tool_hosts`), else `0`; the sidecar mode forwards search keys only when it is `1`. |
| `TAVILY_API_KEY`, `TAVILY_KEY_INDEX`, `TAVILY_KEY_COUNT` | the selected key of a numbered pool; without a pool an existing `TAVILY_API_KEY` is left as it is. |
| `SANDBOX_PROXY_URL`, `SANDBOX_METER_URL` | only with `PROXY_SANDBOX_BIND`: `http://host.docker.internal:<port>` of the proxy and the meter, for containers the agent starts itself. |
| `COMPARE_REPO`, `COMPARE_WORK`, `COMPARE_AGENTS_DIR`, `BACKBONE_MODEL`, `SMALL_MODEL`, `DOCKER_BRIDGE_IP` | from `compare/env.sh`. |

In the sidecar mode the command runs in a container, and only these variables enter it:
`OPENAI_BASE_URL OPENAI_API_KEY HTTPS_PROXY HTTP_PROXY NO_PROXY METER SANDBOX_METER_URL
PROXY_SANDBOX_BIND HARBOR_SANDBOX PROBE_DIR`, `HOME=$PROBE_DIR`, and with
`HARBOR_FORWARD_SEARCH_CREDS=1` also `SERPER_API_KEY TAVILY_API_KEY TAVILY_KEY_INDEX DDGS_PROXY
SEARCH_ALLOWED_DOMAINS`. Anything else the agent needs (a model name, an agent-specific alias of
the key) is written into the command string by the recipe.

## Reading a run folder

`$COMPARE_WORK/runs/<slug>/<run-name>/` holds:

| file | content |
|---|---|
| `usage.jsonl` | one object per model call: `ts`, `label` (`<slug>/<run-name>`), `path`, `model`, `response_model`, `usage` (the endpoint's usage block: `prompt_tokens`/`completion_tokens` on chat completions and embeddings, `input_tokens`/`output_tokens` on the Responses API), `status`, `latency_s`, `stream`, `req_params` (reasoning effort, sampling parameters, number of tools as sent), `item` (per-item marker), `client`, `request_id`, `error`, `retries_429`, `wait_429_s`, `client_gone`, `stripped_keys`. A refused client is a record with `meter_refused: true` and is not a call. |
| `bodies.jsonl` | one object per call with the request as the agent sent it and the response (`response`, or `response_frames` for a stream); joins to `usage.jsonl` on `request_id`. It contains benchmark questions and model answers. No headers are written, so no key enters it. Disable with `METER_BODY_DIR=off`. |
| `egress.jsonl` | one object per connection attempt through the proxy: `host`, `port`, `method`, `allowed`, `client`, and `denied`, `meter_only`, `refused_client` or `connect_error` where they apply. |
| `egress.policy.jsonl` | one object per proxy start: the resolved policy (`mode` `allowlist` or `allow_all`, every `allow` and `deny` entry with its port pin, `loopback_only_hosts`, `client_cidrs`, `listen`, `bind_error`). |
| `probe.out` | the command's standard output and error, with a start line and an exit line. |
| `proxy.out`, `meter.out` | output of the two helpers (the policy banner, the admitted clients). |

```bash
RUN=$COMPARE_WORK/runs/<slug>/<run-name>
python3 compare/metering/usage_meter.py --summary $RUN/usage.jsonl                    # calls, tokens, cost, by model
python3 compare/metering/usage_meter.py --summary $RUN/usage.jsonl --paid-items 25 --group-by item
python3 compare/metering/cost_gate.py --logs $RUN --instances 1 --full-set 500 --model "$BACKBONE_MODEL" \
        --benchmark <slug> --system <agent>                                            # projection from a one-instance probe
python3 compare/metering/gates.py --system <agent name> --benchmark <slug> --log $RUN/probe.out \
        --expect-model "$BACKBONE_MODEL" --egress-log $RUN/egress.jsonl \
        --run-policy benchmarks/<slug>/run_policy.json
```

The summary reports two costs: `cost_usd` bills every input token at the input rate;
`cost_usd_cached_input_at_tenth` bills cached input at a tenth of it, the rule the coding agent's
cost is computed by. Cost per item must be divided by the items the run paid for, not by the items
requested: a run that resumes skips the ids whose records exist. Pass that number as `--paid-items`
(`paid_begin` / `paid_end` of `patch_guard.sh` count it), or put a marker on each call
(`X-Meter-Item` request header, or `METER_ITEM_FILE`, a path the driver rewrites with the id it is
working on) and use `--group-by item`.

A reasoning-effort audit is a read of `req_params.reasoning_effort` over `usage.jsonl`: every call of
the backbone model carries the effort that was actually sent.

`gates.py` exits 0 when all gates pass, 1 when a gate cannot decide (for example no scaffold
signature is recorded for the agent), 2 when a gate fails. The `scaffold` gate reads a small table
of per-agent signatures (`SCAFFOLD_SIGNATURES`): a pattern that only this agent's own stages emit.
The table is keyed by the agent's printed name (`ReLoop`, `AgentSPEX`, `S1-NexusAgent`), which is
what `--system` takes; for any other agent the gate cannot decide.

## Blocking hosts

A run refuses nothing on an `open_web` benchmark, on either side. When the scan of the traces finds that
an instance reached a leaked answer (a copy of the benchmark, an answer site), the paper removes the
instance from both agents or runs it again with the leaking sites blocked, in the container's network
and in the purpose-built agent's search tools. The tools for such a run:

- Purpose-built agent: `PROBE_EXTRA_DENY=<host>,<host>,...` and, for the two Hugging Face hosts,
  `PROBE_DENY_HUGGINGFACE=1`, set in the environment of `python -m compare sota run`; the runner adds the
  recipe's own `network.deny`. The dry run prints the resulting list (`network ... refused:`). An agent
  whose search or page reader runs outside the proxy takes the same hosts through its own option
  (`S1_SEARCH_EXCLUDE_DOMAINS` with `S1_SEARCH_EXCLUDE_IN_SANDBOX=1` for S1-NexusAgent,
  `FRONTIERAGENT_EXTRA_DENY_HOSTS` for FrontierAgent; their NOTES.md).
- Coding agent: `compare/harness/tools/route_through_proxy.py` sends the HTTP(S) traffic of the tasks
  of a new task set, made of copies of the affected tasks, to a deny-list proxy, and
  `compare/harness/tools/deny_hosts.txt` is the list of hosts (Hugging Face among them) that both
  sides share:

```bash
mkdir $COMPARE_WORK/tasks/<slug>_blocked
cp -r $COMPARE_WORK/tasks/<slug>/<slug>-<NNNNN> $COMPARE_WORK/tasks/<slug>_blocked/    # each affected instance
python -m compare.harness.tools.route_through_proxy $COMPARE_WORK/tasks/<slug>_blocked
python3 compare/metering/egress_proxy.py --allow-all \
    $(grep -v -e '^#' -e '^$' compare/harness/tools/deny_hosts.txt | sed 's/^/--deny /') \
    --bind $DOCKER_BRIDGE_IP --client-cidr 172.17.0.0/16 --port 52815 \
    --log $COMPARE_WORK/runs/<slug>/blocked_egress.jsonl &
python -m compare run --tasks $COMPARE_WORK/tasks/<slug>_blocked --agent codex \
    --extra-allow-host $DOCKER_BRIDGE_IP
```

  The prompt is unchanged: the network is live, minus the denied hosts. The coding agent's built-in
  web search runs at the model provider and cannot be blocked this way; the trace scan covers it.

## Proxy-only mode and sidecar mode

**Proxy-only (default).** The command runs as a host process with `HTTP(S)_PROXY` set. Clients that
honour the proxy convention (`requests`, `httpx`, `urllib`, the `openai` client) are confined to the
allowlist and logged. A program that opens a raw socket is not covered, so a clean log is evidence
and not proof. This mode fits agents that only call the model and fixed services.

**Sidecar (`HARBOR_SANDBOX=1`).** The command runs in a container (`RUN_IMAGE`, default
`python:3.12-slim`) that joins the network namespace of Harbor's egress-control sidecar, the
boundary the coding agent's tasks run under. The sidecar redirects all outbound TCP to its own
filter and rejects everything else, and its allowlist holds exactly two entries, the meter and the
proxy of this run as `IP:PORT`. Model-written code therefore cannot leave unseen, and everything
that is permitted is still logged. Mounts are explicit (`HARBOR_MOUNTS="SRC:DST[:ro] ..."`): the
agent's clone, its environment and its inputs are named one by one, and benchmark files with gold
answers are not mounted. Use this mode for agents that execute model-written code.

```bash
export SIDECAR_IMAGE=<the sidecar image, see below>
HARBOR_SANDBOX=1 PROXY_SANDBOX_BIND=$DOCKER_BRIDGE_IP PROXY_SANDBOX_CIDR=172.17.0.0/16 \
HARBOR_MOUNTS="$COMPARE_AGENTS_DIR/<agent>:$COMPARE_AGENTS_DIR/<agent>:ro $RUN_INPUTS:$RUN_INPUTS:ro" \
  compare/metering/probe.sh <slug> <run-name> "" '<command>'
```

`SIDECAR_IMAGE` has no default. Harbor builds the image from its build context
`src/harbor/environments/docker/harbor-docker-egress-control-sidecar/` the first time it runs a task
with a network allowlist in its Docker environment, and tags it
`harbor-prebuilt:harbor-docker-egress-control-sidecar--<hash>`. After one coding-agent run of a
closed benchmark with Harbor at the commit and patches of `compare/third_party/harbor`,
`docker images | grep egress-control-sidecar` shows it; it can also be built directly from the
build context named above with `docker build`. Images are never pulled by `harbor_sandbox.sh`: both images must be
present locally. `harbor_gost_nosniff.yaml` replaces the sidecar's filter configuration with one
that has protocol sniffing switched off, because sniffing cuts plain-HTTP responses that take longer
than about 15 seconds, which is every slow model call to the meter; `HARBOR_GOST_CONFIG=stock`
keeps the image's own file.

Agents that start their own sandbox containers (rather than running inside one) set only
`PROXY_SANDBOX_BIND` and `PROXY_SANDBOX_CIDR` and hand `SANDBOX_PROXY_URL` / `SANDBOX_METER_URL` to
those containers.

## Endpoint configuration

The meter forwards requests unchanged to whatever `OPENAI_BASE_URL` names. Behaviour that some
endpoints need is configuration, off unless set:

| variable | use |
|---|---|
| `METER_STRIP_KEYS` | comma list of top-level request keys removed before forwarding (logged per call as `stripped_keys`). For endpoints that reject a parameter a client library always sends, for example sampling parameters with a reasoning model, or `parallel_tool_calls`. A SOTA agent run started by `python -m compare sota run` never inherits it: the runner clears it unless the recipe declares `meter_strip_keys`. |
| `METER_429_RETRIES` (default 8), `METER_429_BASE_WAIT` (default 15) | an HTTP 429 is waited out and the identical request sent again: `Retry-After` if present, else base wait times attempt, at most 120 s. `0` disables it. The waits are on each record. |
| `METER_MODEL_PREFIXES` | comma list of provider prefixes removed from a model id before the price lookup, for endpoints that name a model `<route>-<model>`. |
| `METER_REQUEST_ID_HEADERS` | comma list of response headers tried for the request id after `x-request-id`. |
| `METER_ANTHROPIC_BEARER=1` | on a path containing `/anthropic/`, sends the `x-api-key` value as a Bearer token. |
| `METER_CLAUDE_CACHE=auto` | adds prompt-caching markers to Claude requests that carry none (the prompt is unchanged). |
| `METER_CLAUDE_FLATTEN=1` or a list of name parts | joins list-shaped Claude replies on a chat-completions route into one string for clients that expect a string. |
| `METER_BODY_DIR`, `METER_BODY_MAX_KB` (512), `METER_BODY_BUDGET_MB` (3072), `METER_BODY_MIN_FREE_GB` (15) | where bodies are captured (`off` disables) and the three limits that stop capture before it fills a disk. |
| `METER_PRICES` | a price file for `usage_meter.py --summary` and `cost_gate.py`. |

Prices: `usage_meter.py` holds a table of example rates per model (USD per 1M tokens), and
`prices.example.json` holds the same table. Copy it to `prices.json` (read by `cost_gate.py` by
default) or pass it with `--prices`, and replace the rates by what your endpoint charges. A model
that is not listed is priced by the meter at the rate of `gpt-5-6-sol` and named under
`unpriced_models_at_sol_rate`; `cost_gate.py` prices it at its fallback rate and says so.

## Checking a clone before and during a run

```bash
. compare/metering/patch_guard.sh
patch_reconstruct "$COMPARE_AGENTS_DIR/<agent>" <pinned commit> sota_agents/<agent>/patches ALL || exit 5
guard_begin "$RUN/<run-name>" clone="$COMPARE_AGENTS_DIR/<agent>"      # fingerprint what the run mounts
paid_begin  "$RUN/<run-name>" "$IDS_CSV" "$RUN/out/{id}/record.json"
compare/metering/probe.sh ... &  guard_start $!;  wait $!;  rc=$?
guard_end; paid_end; guard_exit $rc
```

`patch_reconstruct` takes the patched files as they are at the clone's `HEAD`, applies the patch
series in order and requires a byte-identical working tree. A per-patch reverse check cannot do
this once two patches touch the same lines. The header of `patch_guard.sh` documents every function.

## Rules the layer encodes

**Search follows the run policy, never the launching shell.** `web_mode: open_web` means
unrestricted search. A closed benchmark with `tool_hosts` restricts search to exactly those hosts,
the same list the coding agent's container is allowed. A closed benchmark without `tool_hosts` gets
a domain that matches nothing, not an empty setting, because at least one search backend reads empty
as unrestricted. Before the first scored run of a new agent: find where its search tool is
registered, check what its backend does with an empty allowlist, check that the variable it reads
is the one `run_env.sh` sets, and after the run read `egress.jsonl` for the hosts it reached.

**What makes a published system a usable point of comparison.** These are the general rules behind
the choice and the handling of the purpose-built agents; `compare/sota/schema/` holds two JSON
schemas in which a recipe can declare them, and `compare/sota/check_alignment.py` checks the
declaration.

1. The published number counts tasks solved on this benchmark, not tasks constructed, and not a
   score on another benchmark. Read the scorer's code, not the paper's sentence about it, check
   every metric column the paper reports, and cite the paper version and the commit.
2. State the exact set that was scored. If the agent scored a subset, the comparison is on that
   subset; check candidate sets for overlap before back-solving a denominator.
3. What the agent learns decides whether it can be moved to another backbone: nothing (a
   configuration change), text such as an optimised prompt or a memory (the search can be re-run),
   or weights (it cannot be moved; its number can only be cited).
4. Record what the agent has seen of the scored set: nothing, a fitted part (give the fraction), or
   gold labels during evaluation. Each of these favours the purpose-built agent, so a result in
   favour of the coding agent survives it and the opposite result needs the caveat.
5. Environment or method: would the agent still be itself without the component? If yes (a solver,
   a sandbox, a formula library, the model endpoint, the reasoning effort), it is environment and
   both sides get it. If no (its own retriever, embedding model, optimised prompt), it is the method
   and is not handed to the coding agent.
6. The two sides share the backbone model. A published score from another backbone is a reference
   point, not a number this system claims to reproduce.
7. A run is shown to be correct without matching the published score: the agent's shipped
   configuration is used verbatim with the hyperparameters the paper states, the trace shows that
   every stage of the method executed (`gates.py scaffold`), its intermediate artifacts exist and
   are well-formed, and the score is not below the bare backbone.

## Offline tests

```bash
python3 -m unittest discover -s tests/metering -p "test_*.py" -v
python3 tests/metering/meter_selftest.py                 # the meter alone, scenario by scenario
python3 tests/metering/meter_body_capture_selftest.py    # body capture and its guards
python3 compare/metering/gates.py --selftest             # the network gate on synthetic runs
```

The tests start a dummy model endpoint, the meter and the proxy on loopback ports, and run
`probe.sh` once against the dummy endpoint. They need no key and no network; `bash` and `ss` are
needed for the `probe.sh` test, which is skipped without them.
