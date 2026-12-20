# Recipes of the purpose-built (SOTA) agents

Each folder `sota_agents/<id>/` is the recipe of one purpose-built agent of the paper: which upstream
repository and commit it is, which changes are applied to it, how it is run on its benchmark, and how
its answers are scored. This file is the contract every recipe follows. The generic runner
(`python -m compare sota ...`, code in `compare/sota/`) reads only what this contract defines, so one
set of commands serves all recipes:

    python -m compare sota check                                  # static check of all recipes
    python -m compare sota setup <id>                             # clone at the pinned commit, apply the patches
    python -m compare sota run   <id> <benchmark> --ids <ids.json>
    python -m compare sota score <id> <benchmark> --run <run folder>

`compare/sota/README.md` describes the commands; `compare/metering/README.md` describes the usage
meter, the egress proxy and the sidecar that every run goes through.

## The 17 recipes

| recipe | agent | benchmarks | upstream (pinned commit) | license | sandbox | services | patches |
|---|---|---|---|---|---|---|---|
| `agentspex` | AgentSPEX | elaipbench | [ScaleML/AgentSPEX](https://github.com/ScaleML/AgentSPEX) `b36677cee53e` | Apache-2.0 | host | docker_image, index | 1, included |
| `ark` | ARK | stark | [mims-harvard/ark](https://github.com/mims-harvard/ark) `8d3191b9de1e` | MIT | sidecar, entered by the runner | index, docker_image | 4, included |
| `astra` | ASTRA | sstqa_zh | [zjukg/ASTRA](https://github.com/zjukg/ASTRA) `b12d12a5e9fe` | none stated | sidecar, entered by the runner | embedding, docker_image | 3, not included |
| `cacherag` | CacheRAG | crag | [ysunbp/CacheRAG-code](https://github.com/ysunbp/CacheRAG-code) `db58ba5f5cfd` | none stated | host; whole set only | gpu, docker_image, mock_api, index | 3, not included |
| `crit` | CRIT | mortarbench | [mtoles/MortarBench](https://github.com/mtoles/MortarBench) `4e6c9a227f29` | none stated | host | none | 3, not included |
| `datastorm` | DataSTORM | insightbench | [stanford-oval/DataSTORM](https://github.com/stanford-oval/DataSTORM) `29ba2031290e` | Apache-2.0 | sidecar, entered by the runner | postgres, search, docker_image | 5, included |
| `earth_agent` | Earth-Agent | earthbench | [opendatalab/Earth-Agent](https://github.com/opendatalab/Earth-Agent) `ca1dfaef7506` | MIT | sidecar, entered by the runner | docker_image | 3, included |
| `ensi_rag` | EnSI-RAG | oolong | [RamonMeng/EnSI-RAG](https://github.com/RamonMeng/EnSI-RAG) `021ffa60883a` | none stated | sidecar, entered by run.sh | docker_image, index | none |
| `frontieragent` | FrontierAgent | frontierscience_research | [ApodexAI/FrontierAgent](https://github.com/ApodexAI/FrontierAgent) `9e533db6f6c3` | Apache-2.0 | sidecar, entered by the runner; one instance per sandbox | search, docker_image | 8, included |
| `gsem` | GSEM | medagentsbench | [unname797/gsem](https://github.com/unname797/gsem) `9feffd2ff590` | none stated | sidecar, entered by the runner | embedding, gpu, docker_image | 6, not included |
| `moca_agent` | MoCA* | multihiertt, financemath | [UBC-NLP/MoCA-Agent](https://github.com/UBC-NLP/MoCA-Agent) `f8004486749f` | MIT | multihiertt: sidecar, entered by run.sh; financemath: host | docker_image | 2, included |
| `rarg` | RARG | bright | [LeqsNaN/RARG](https://github.com/LeqsNaN/RARG) `58ba60e93b86` | MIT | sidecar, entered by the runner | index, embedding, gpu, docker_image | 2, included |
| `reloop` | ReLoop | industryor | [junbolian/ReLoop](https://github.com/junbolian/ReLoop.git) `176a79072312` | LicenseRef-ReLoop-Research-and-Education-1.0 | host | none | 1, included |
| `remem` | REMem-I | test_of_time | [intuit-ai-research/REMem](https://github.com/intuit-ai-research/REMem) `d87840be922c` | Apache-2.0 | sidecar, entered by the runner | embedding, gpu, docker_image | 6, included |
| `s1_nexusagent` | S1-NexusAgent | biomni_eval1, chembench, matscibench | [CASIA-LM/S1-NexusAgent](https://github.com/CASIA-LM/S1-NexusAgent) `be56be5e22b2` | Apache-2.0 | own | docker_image, search, index | 10, included |
| `searchos` | SearchOS | gisa | [antins-labs/SearchOS](https://github.com/antins-labs/SearchOS) `31d9e4248f02` | MIT | sidecar, entered by the runner | search, docker_image | 4, included |
| `tabfact_dspy` | CoT+MIPROv2 | scitab | [xiaodu0123/tabfact-prompt-optimization](https://github.com/xiaodu0123/tabfact-prompt-optimization) `df4beb245b57` | MIT | sidecar, entered by run.sh | docker_image | 4, included |

"sandbox" is where the agent's code runs (section 3). "not included" means the patch files are not
part of this repository because the upstream project states no license; `NOTES.md` of the recipe
describes each change, and `setup` asks for the files to be placed in `patches/`.

## 1. Files of a recipe

| file | required | content |
|---|---|---|
| `recipe.yaml` | yes | the deployment in machine-readable form (section 2) |
| `README.md` | yes | what the agent is, upstream and license, the three commands, what is not included |
| `NOTES.md` | yes | each patch, the operating point, data and services to prepare, checks after a run |
| `requirements.lock` or `environment.yml` | yes | the Python environment of the agent (pinned versions) |
| `run.sh` | yes | the agent-specific part of a run (section 5) |
| `score.py` | yes | the scorer (section 5) |
| `prepare.sh` | when the recipe has a host-side step | preparation outside the sandbox (section 5) |
| `patches/NNNN-<name>.patch` | as listed in `recipe.yaml` | the patch series against the pinned commit |
| helpers | no | scripts that `run.sh`, `prepare.sh` and `score.py` call; image build files |

## 2. `recipe.yaml`

Unknown keys and repeated keys are errors. `compare/sota/schema/recipe.schema.json` is the same
contract as a JSON Schema.

| key | values | meaning |
|---|---|---|
| `id` | lower-case letters, digits, `_` | equals the folder name |
| `name` | text | the agent's name as the paper prints it |
| `benchmarks` | list of slugs | folders under `benchmarks/` this recipe runs |
| `upstream.url` | `https://...` | the upstream repository |
| `upstream.commit` | 40 hex digits | the pinned commit; it is the commit `benchmarks/<slug>/run_policy.json` records |
| `upstream.license` | an SPDX identifier, a `LicenseRef-` name, or `none stated` | the license the upstream project states |
| `python` | `3.<minor>` | Python version of the environment |
| `lock` | `requirements.lock` or `environment.yml` | the lock file (pip list or conda environment) |
| `patches` | list of file names | the series, in the order it is applied; may be empty. Given per benchmark when the series depends on the benchmark: each benchmark then has its own clone, `$COMPARE_AGENTS_DIR/<id>.<benchmark>` |
| `patches_included` | `true`, `false` | `false`: the files are not distributed and the user places them in `patches/` |
| `entry.run` | file name | `run.sh` |
| `entry.score` | file name | `score.py` |
| `entry.prepare` | file name, optional | the host-side step; the runner calls it only when it is named here |
| `after_run` | list of `prepare_stop`, `remove_host_dir`; optional | host-side actions after `run.sh` has ended, whatever its exit status (section 5) |
| `backbone.api` | `chat`, `responses` | the API the agent's model calls use |
| `backbone.env` | mapping | what the agent reads (an environment variable, a command-line flag, a configuration key) and what it is set from: the name of a system variable (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `BACKBONE_MODEL`, `SMALL_MODEL`, `JUDGE_MODEL`), or a literal written `"=text"` |
| `backbone.reasoning_effort` | `low`, `medium`, `high`, `endpoint_default` | the effort sent with the backbone's calls; `endpoint_default` when none is sent |
| `meter_strip_keys` | list of request keys, optional | the top-level request keys the usage meter removes before it forwards a call (section 4); absent: none |
| `backbone.small_model_roles` | list of text | the roles that run on `SMALL_MODEL`; empty when there is none |
| `services` | list of `{kind, what, start}` | what must exist before a run; `kind` is one of `embedding`, `gpu`, `index`, `docker_image`, `search`, `postgres`, `mock_api` |
| `secrets` | list of variable names | the credential variables the recipe uses; must contain `OPENAI_API_KEY` (section 4) |
| `network.extra_allow` | list of hosts (`host` or `host:port`), or `[ALL]` | hosts opened in addition to the benchmark's policy (section 3) |
| `network.deny` | list of hosts | hosts the proxy refuses, checked before every allow |
| `sandbox` | `host`, `sidecar`, `own` | where the agent's code runs (section 3) |
| `sandbox_entry` | `runner`, `run_sh` | who enters the sidecar; required when `sandbox` is `sidecar`, absent otherwise |
| `mounts` | `{file: <name>}` and/or `{static: [...]}` | the bind mounts of a runner-entered sidecar (section 3); absent otherwise |
| `run_image` | image name, optional | the image of a runner-entered sidecar container when it is not the default `python:3.12-slim` |
| `instance_selection` | `any` (default), `prefix`, `all`, `one_per_sandbox` | which id lists `run.sh` accepts (section 6) |
| `order_dependent` | `true`, `false` | whether the answer to an instance depends on the instances before it (section 6) |
| `operating_point` | list of statements, or a mapping of named settings | the published configuration the recipe runs |
| `deviations` | list of statements | every difference from the agent's published setting, and every rule of this contract the recipe cannot meet by design |

**Per-benchmark form.** A recipe that runs several benchmarks may give `patches`, `sandbox`,
`sandbox_entry`, `run_image`, `instance_selection`, `meter_strip_keys`, `backbone.reasoning_effort`,
`network.extra_allow` and `network.deny` as a mapping from benchmark slug to value. Such a mapping
names exactly the benchmarks of the recipe:

    benchmarks: [multihiertt, financemath]
    patches: {multihiertt: [0001-a.patch, 0002-b.patch], financemath: [0001-a.patch]}
    sandbox: {multihiertt: sidecar, financemath: host}
    sandbox_entry: run_sh
    instance_selection: {multihiertt: any, financemath: prefix}

With `patches` in this form every benchmark has its own clone, `$COMPARE_AGENTS_DIR/<id>.<benchmark>`;
`setup <id>` sets up all of them and `setup <id> --benchmark <slug>` one.

No other key takes this form.

## 3. Sandbox, mounts and network

Every run goes through `compare/metering/probe.sh`, which starts one usage meter and one egress proxy
for the run and executes the recipe's `run.sh` behind them. `sandbox` says where the agent's code is:

| `sandbox` | `sandbox_entry` | what the runner starts | where `run.sh` executes |
|---|---|---|---|
| `host` | (absent) | `probe.sh` in its default mode | a host process with `HTTP(S)_PROXY` set |
| `sidecar` | `runner` | `prepare.sh`, then `probe.sh` with `HARBOR_SANDBOX=1`, the mount list and the run image | inside the container that shares the sidecar's network namespace |
| `sidecar` | `run_sh` | `probe.sh` with the meter and the proxy also listening on the Docker bridge | on the host side; it calls `compare/metering/harbor_sandbox.sh` itself for the agent command |
| `own` | (absent) | the same as `run_sh` | on the host side; it builds a jail of its own for each question |

Use `host` only for an agent that executes no model-written code. A recipe enters the sidecar itself
(`run_sh`) when host-side work has to happen before and after the agent command within one run;
it then refuses to start if it finds itself inside a sandbox already.

**Mounts.** Nothing is visible inside a runner-entered sidecar unless it is mounted, which is how
files with gold answers stay out of reach. The recipe declares its mounts in one of two ways:

    mounts: {file: mounts.txt}        # written by entry.prepare under the run folder
    mounts: {static: ["$AGENT_DIR:$AGENT_DIR:ro", "$OUT:$OUT"]}

A mount entry is `SRC:DST[:ro]` with absolute paths and no white space, one per line in the file.
In `static` entries `$AGENT_DIR`, `$AGENT_VENV`, `$OUT`, `$RECIPE_DIR` and `$COMPARE_REPO` are
expanded. The runner passes exactly these entries and adds none. It refuses to start when a mount
source does not exist, and when the mounts do not make `run.sh` and the ids file visible inside.
A `run_sh` or `own` recipe names its mounts in `run.sh` itself.

**Network.** The egress proxy of a run admits the model endpoint (for the usage meter only), the
`tool_hosts` of `benchmarks/<slug>/run_policy.json`, and the recipe's `network.extra_allow`.
Everything else is refused, and every attempt is logged. A benchmark's `web_mode: open_web` does not
open the proxy by itself: it makes the agent's search unrestricted and lets the search keys through.
A recipe therefore states the hosts its agent needs:

- `extra_allow: []` keeps the benchmark's own policy.
- `extra_allow: [ALL]` opens every host, still logged, and refuses nothing: the network of the
  coding agent's task on a benchmark whose own policy is `open_web`, which every recipe uses on such
  a benchmark. `ALL` stands alone in its list and belongs to `open_web` benchmarks.
- `extra_allow: [<host>]` on a closed benchmark *widens* the policy by one host, and `deviations` or
  `services` say why (a hosted dataset, a relay to a local service). On an open-web benchmark a list
  of hosts would *narrow* the agent below the coding agent's network.
- `extra_allow: ["127.0.0.2:18900"]` admits that port of the address only. A loopback or bridge
  address without a port admits every service the machine binds on all its addresses, so a relay
  to a host service is named with its port.
- `deny` lists hosts refused in every case. The caller adds hosts with `PROBE_EXTRA_DENY`, and
  `PROBE_DENY_HUGGINGFACE=1` refuses `huggingface.co` and `hf.co`, for a run with leaking sites blocked
  (`compare/metering/README.md`, "Blocking hosts").

`python -m compare sota check` reports each recipe that narrows or widens a benchmark's policy.

## 4. The environment of `prepare.sh` and `run.sh`

Set by the runner for both scripts:

| variable | value |
|---|---|
| `AGENT_DIR` | the patched clone: `$AGENT_DIR` if set, else `$COMPARE_AGENTS_DIR/<id>` |
| `AGENT_VENV` | the agent's Python environment: `$AGENT_VENV` if set, else `$AGENT_DIR/.venv` |
| `COMPARE_REPO`, `COMPARE_WORK`, `COMPARE_AGENTS_DIR` | the locations of `compare/env.sh`, as absolute paths |
| `BACKBONE_MODEL`, `SMALL_MODEL` | the model names (defaults `gpt-5.6-sol`, `gpt-5.6-luna`) |
| `JUDGE_MODEL` | `$JUDGE_MODEL` if set, else `judge_model` of the benchmark's run policy; unset when neither exists |
| `DOCKER_BRIDGE_IP` | default `172.17.0.1` |

Removed by the runner from the environment of every script: `HARBOR_SANDBOX`, `HARBOR_MOUNTS` and
`METER_STRIP_KEYS`. `METER_STRIP_KEYS` makes the usage meter remove request keys before it forwards
a call; a run gets it only as the recipe declares it (`meter_strip_keys`), so with the key absent the
endpoint receives every request exactly as the agent sent it. `run --dry-run` prints the value the
meter receives.

**A `run.sh` that enters a sandbox itself** (`sandbox_entry: run_sh`, `sandbox: own`) sends that
sandbox to the meter and the proxy at `DOCKER_BRIDGE_IP`, while `probe.sh` binds them to
`PROXY_SANDBOX_BIND` for the network `PROXY_SANDBOX_CIDR`. The runner sets `PROXY_SANDBOX_BIND` to
`DOCKER_BRIDGE_IP` when it is unset, and refuses a run in which `PROXY_SANDBOX_BIND` differs from
`DOCKER_BRIDGE_IP` or `PROXY_SANDBOX_CIDR` does not contain it.

Added by `probe.sh` for `run.sh`:

| variable | value |
|---|---|
| `OPENAI_BASE_URL` | the usage meter of this run, not the endpoint: every model call is counted. A recipe whose agent reads the endpoint under another name assigns that name from this variable |
| `METER`, `OPENAI_BASE_PATH` | the meter's address and the path appended to it |
| `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY` | the egress proxy; the meter is excluded from it |
| `PROBE_DIR` | the run folder |
| `SEARCH_ALLOWED_DOMAINS`, `HARBOR_FORWARD_SEARCH_CREDS` | the search policy derived from the benchmark's run policy |
| `TAVILY_KEY_INDEX`, `TAVILY_KEY_COUNT` | the selected key of a numbered pool, when one is defined |
| `SANDBOX_PROXY_URL`, `SANDBOX_METER_URL`, `PROXY_SANDBOX_BIND`, `PROXY_SANDBOX_CIDR` | for every mode but `host`: the proxy and the meter as containers reach them |

**Credentials.** Of the credential variables of the comparison system (`OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `TAVILY_API_KEY`, `SERPER_API_KEY`, `JINA_API_KEY`, `HF_TOKEN`) a recipe's
scripts receive only those listed under `secrets`; the others are removed from their environment.
Credentials are read from the environment and are never written into a command line or a run record.

**Inside a runner-entered sidecar** only these variables exist: `OPENAI_BASE_URL`, `OPENAI_API_KEY`,
`HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, `METER`, `SANDBOX_METER_URL`, `PROXY_SANDBOX_BIND`,
`HARBOR_SANDBOX=1`, `PROBE_DIR`, `HOME` (the run folder), and, when the benchmark's policy opens the
web, `SERPER_API_KEY`, `TAVILY_API_KEY`, `TAVILY_KEY_INDEX`, `DDGS_PROXY`, `SEARCH_ALLOWED_DOMAINS`.
The runner therefore writes `AGENT_DIR`, `AGENT_VENV`, the model names and the locations into the
command it hands to `probe.sh`, so `run.sh` sees them in every mode. Anything else a `run.sh` needs
inside the sidecar is written by its own `prepare.sh` into a settings file under the run folder,
which `run.sh` reads; that file is private to the recipe and the runner does not read it. A key the
sidecar does not forward is passed the same way, as a file that `prepare.sh` places outside the run
folder and mounts read-only.

## 5. The three scripts

    prepare.sh --benchmark <slug> --ids <ids.json> --out <run folder>
    run.sh     --benchmark <slug> --ids <ids.json> --out <run folder>
    score.py   --benchmark <slug> --run <run folder> --out <scores.jsonl>

`<run folder>` is `$COMPARE_WORK/runs/<slug>/<run name>/`, the folder in which `probe.sh` writes
`usage.jsonl`, `egress.jsonl` and `probe.out`; the agent's records therefore lie beside the logs of
the run. `<ids.json>` is a copy the runner writes into the run folder (section 6).

**`prepare.sh`** runs on the host, before the metered environment and any sandbox start. It makes
no model call. It does what must not or cannot happen inside the sandbox: reading files that carry
gold answers and writing gold-free copies, checking services, starting a host process the run needs.
With `mounts: {file: ...}` it writes that file. It refuses with a non-zero exit status, in which case
nothing is run. A `run.sh` that is started without the runner may call its own `prepare.sh`.

**`run.sh`** runs the agent on the requested instances and leaves one record per instance under the
run folder, in the layout its `score.py` reads. Its exit status is the status of the run: 0 when
every requested instance has a record, non-zero otherwise. Further settings of a recipe are
environment variables documented in its `NOTES.md`; `run --env NAME=VALUE` passes one to both
scripts in every sandbox mode.

**`after_run`** actions run on the host after `run.sh` has ended, also after a failure:
`prepare_stop` calls `prepare.sh --stop --out <run folder>` (to stop a host process that
`prepare.sh` started); `remove_host_dir` deletes `<run folder>.host`, the folder in which a
`prepare.sh` keeps files that must not be visible inside the sandbox, such as a key file.

**`score.py`** scores a run folder with the benchmark's evaluator and writes `scores.jsonl`
(section 7). It runs on the host after the run has ended, so the gold answers it reads are never in
reach of the agent. It accepts further optional arguments of its own. A scorer that calls a judge
model is run behind the usage meter (`score --metered`).

## 6. Instances

**The ids file** is a JSON list of integers, or a JSON object with that list under `ids`:

    [3, 17, 42]
    {"benchmark": "stark", "ids": [3, 17, 42]}

An id is the 0-based instance index of the benchmark, the index of
`$COMPARE_WORK/instances/<slug>/_cmp/variables/instance_<i>/`, the folder in which
`python -m compare.harness.materialize <slug>` writes the instance; a recipe script that reads
instances reads them there. The order of the list is the order of the run, and an
id appears once. `benchmarks/<slug>/paper_sample.json` is such a file and is the default of `run`.
Where its `ids` are in another id space the file says so under `id_space` and carries the instance
indices under `instance_index`; the runner then takes that list. The runner writes the ids it passes
on as `{"benchmark": ..., "ids": [...]}` to `<run folder>/sota_ids.json`.

**`instance_selection`** says which lists a `run.sh` accepts:

| value | meaning |
|---|---|
| `any` | any list of instance indices |
| `prefix` | the first k instances of the benchmark, or all of them (the agent has no instance selector): the ids are 0, 1, ..., k-1 in this order |
| `all` | the whole instance set only (0 .. `emit_n`-1 of the benchmark's run policy, in any order); `probe` and `run --limit` refuse |
| `one_per_sandbox` | exactly one id per invocation. The runner starts one sandbox per id: prepare, run and after-run for each, in run folders `<run name>.<id>`, with a link to each in `<run name>/`, the folder to give to `score` |

`run`, also with `--dry-run`, refuses an id list that `prefix` or `all` excludes.

**`order_dependent: true`** means the agent carries state from one instance to the next (a cache or
memory that grows as it answers), so an instance's answer depends on which instances ran before it.
For such a recipe the following are not allowed, by the runner or by hand:

- running a subset that is not a prefix, or the instances in another order than the file gives;
- splitting the list over several sandboxes, processes or workers (`one_per_sandbox` is excluded);
- resuming a run in a folder that already holds records: a run starts in an empty folder;
- repeating single instances to replace their records: the unit that can be repeated is the whole run;
- measuring the cost of one instance on a one-instance run.

`instance_selection` of such a recipe is `all` or `prefix`.

## 7. `scores.jsonl`

One JSON object per line, at most one line per instance:

| key | value |
|---|---|
| `id` | the instance index (integer), unique in the file |
| `score` | a number (1.0 or 0.0 for a right-or-wrong metric, a graded value otherwise), or `null` when the instance could not be scored |
| `correct` | `true`, `false`, or `null` for a graded metric or an unscored instance |
| `answer` | the agent's answer as it was scored, or `null` when there is none |

An instance for which the run left no usable answer is a line with `score: null`, or has no line;
which of the two a scorer does is stated in its docstring. A reader of the file therefore compares
its ids with the requested ones (`sota_ids.json` in the run folder) and does not take the number of
lines as the number of instances.

A recipe may add keys (the evaluator's verdict, a second reading of the score). The aggregate over
the file, when a scorer writes one, is `<scores>.aggregate.json` beside it (for `scores.jsonl`:
`scores.aggregate.json`), holding the benchmark evaluator's own aggregate. The statistics of the
comparison are computed from `scores.jsonl` of both agents, not from the aggregate.
