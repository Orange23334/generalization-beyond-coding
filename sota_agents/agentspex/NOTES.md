# AgentSPEX: deployment notes

## The agent

AgentSPEX (https://github.com/ScaleML/AgentSPEX, Apache-2.0) is a workflow language and the harness
that runs it. Each benchmark has a workflow file; for ELAIPBench it is
`src/benchmarks/elaipbench/elaipbench_agent.yaml`: five steps (skim the paper's structure, analyze
the question, collect evidence passages, judge each option, re-check), `enabled_tools: []`. The
runner `src/benchmarks/elaipbench/run.py` loads the 403 questions from the Hugging Face dataset
`KangKang625/ELAIPBench`, renders one workflow per question (the full paper text is part of every
step's prompt) and writes one JSON record per question.

## What is changed

The agent's code is not patched. The run uses a modified copy of the workflow file,
`elaipbench_agent_medium.template.yaml`, passed with `--workflow-file`:

| setting | upstream | here | why | restore upstream |
|---|---|---|---|---|
| `config.model` | `gpt-5` | `openai/responses/<BACKBONE_MODEL>` | The backbone of the comparison. LiteLLM's `openai/responses/` route calls the Responses API and returns the chat shape the harness parses; on chat completions the backbone refuses function tools together with a reasoning effort, and the harness sends tool definitions regardless of the workflow. | use the upstream file |
| `config.temperature` | `1.0` | removed | The backbone accepts only its default temperature and refuses any other value; 1.0 is that default, so leaving the parameter out samples the same way. | use the upstream file |
| `config.model_kwargs.reasoning_effort` | `high` | `medium` | Both agents of the comparison run at medium effort. | set `high` in the template |

`run.py --model` is not used: it would have to carry the same `openai/responses/` prefix.

The profile `writing_min` that the patch below adds registers four tool modules, the ones that hold
the five tools of AgentSPEX's WritingBench workflow; the ELAIPBench workflow calls none of them and
needs the profile only so that the server starts from the small image.

| patch | what it changes | why | restore upstream |
|---|---|---|---|
| `0001-slim-sandbox-profile.patch` | `src/sandbox_vm/mcp/server.py` reads the profile name from `VM_PROFILE` (upstream hard-codes `default`) and a profile may list `enabled_modules`; `mcp_server_tool_config.yaml` gains the profile `writing_min` (four modules). | The harness opens a session to the MCP tool server when it starts, even for a workflow without tools. Upstream's server image is a multi-gigabyte desktop image; with this profile the server runs from the small image of `Dockerfile.slim`. It does not touch the workflow or the model calls. | leave `VM_PROFILE` unset, or run upstream's own server image |

## Operating point

Upstream's workflow with the three settings above changed, all 403 questions, `--max-parallel 4 --skip-eval`. The published
AgentSPEX score on ELAIPBench was obtained with GPT-5 at high reasoning effort; the comparison in
the paper runs both agents at medium.

## Services and data

- **MCP tool server.** Build the image once (`docker build -t agentspex-slim:local -f
  Dockerfile.slim .`). `run.sh` starts it on `127.0.0.1:8080` when the port is free, mounts the
  clone's `src/` read-only, gives it no credential, and stops it afterwards. The client finds it
  through `MCP_PORT=8080` and `MCP_BASEPATH=/mcp`; its default port is 7002, where nothing listens.
- **Dataset.** `run.py` calls `datasets.load_dataset("KangKang625/ELAIPBench",
  data_files="elabench.jsonl", split="train")` and has no option for a local file. The run sits
  behind an egress proxy that admits only the model endpoint, so the dataset is fetched before the
  run: `prepare.sh` runs on the host, outside the metered environment, and makes the same call with
  the agent's interpreter into a cache of its own (`HF_HOME` = `AGENTSPEX_HF_HOME`, default
  `$COMPARE_WORK/datasets/agentspex_hf`). It then repeats the call in offline mode and refuses unless
  it returns the 403 questions. `run.sh` starts the runner with the same `HF_HOME` and with
  `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`, so the runner reads the cache and sends no request
  to the Hub. A cache that already loads offline is reused without a download; delete the folder to
  fetch the dataset again. The dataset is public; no Hub token is needed or forwarded. Question id =
  row index = instance index of the benchmark folder; `--ids` is passed on as `--question-ids`,
  which selects the questions in dataset order.

The run takes place on the host behind the egress proxy, which admits only the model endpoint. The
workflow executes no model-written code and calls no tool. Questions are independent; nothing is
order-dependent.

## Settings

`run.sh` reads these variables; `python -m compare sota run ... --env NAME=VALUE` passes one.

| variable | default | meaning |
|---|---|---|
| `AGENTSPEX_PARALLEL` | 4 | `--max-parallel` of the runner |
| `AGENTSPEX_MCP_IMAGE` | `agentspex-slim:local` | the image of the MCP tool server |
| `AGENTSPEX_MCP_PORT` | 8080 | the loopback port the server is published on |
| `AGENTSPEX_HF_HOME` | `$COMPARE_WORK/datasets/agentspex_hf` | the dataset cache that `prepare.sh` fills and the runner reads offline |

The materialized instances are read by `score.py` from
`$COMPARE_WORK/instances/elaipbench/_cmp/variables/`, where
`python -m compare.harness.materialize elaipbench` writes them.

## Checks that catch a silently wrong run

- **A `.env` file above the harness.** The harness calls `load_dotenv(find_dotenv(),
  override=True)`: a `.env` in the clone or a parent folder that sets `OPENAI_BASE_URL` or
  `OPENAI_API_KEY` replaces the metered endpoint, and the calls bypass the usage meter. `run.sh`
  refuses to start in that case.
- **Reasoning effort dropped by LiteLLM.** The harness calls LiteLLM with `drop_params=True`, and
  LiteLLM keeps `reasoning_effort` only for model names it recognizes as reasoning models (a name
  containing `gpt-5` is one). With another model name the effort is dropped without an error; add
  `allowed_openai_params: ["reasoning_effort"]` to the workflow's `model_kwargs` and check the
  meter's log. Each rendered workflow (`out/runs/question_<i>.yaml`) must show
  `reasoning_effort: medium`.
- **Temperature.** The harness has its own default temperature (0.2), which LiteLLM drops for the
  same class of model names. With another name the request carries it and the backbone refuses it.
- **`Completed N/N` is not a success signal.** The harness's outer loop can report a workflow as
  completed although its first step died on a refused key or parameter. In the score summary
  `n_failed`, `n_missing` and `n_refused_gold_mismatch` must be 0, and the meter should show about
  five calls per question.
- **Dataset drift.** `n_refused_gold_mismatch` above 0, or a question count other than 403, means
  the cached dataset differs from the one the benchmark folder was built from.
- **Network.** `egress.jsonl` of the run must show no host other than the model endpoint; a refused
  request to `huggingface.co` means the runner did not start in offline mode or the cache is
  incomplete.
- **MCP server not reachable.** The harness fails at start; `run.sh` waits for an HTTP reply from
  the server before it starts the runner.
