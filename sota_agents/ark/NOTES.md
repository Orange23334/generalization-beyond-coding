# ARK on STaRK-PrimeKG: deployment notes

## The agent

ARK (arXiv:2601.13969) retrieves entities from a knowledge graph. It gives the model two tools
over the graph, BM25 search over node descriptions and one-hop neighborhood expansion that composes
into multi-hop traversal, plus a tool to add a node to the answer and a tool to finish. Three agents
run in parallel for up to 20 steps each, and nodes are ranked by how many agents selected them.

The code is the authors' release, `https://github.com/mims-harvard/ark` at commit
`8d3191b9de1ebf05a69ff88821edd08fc050760b`. The repository has no LICENSE file; its README states
"ARK is released under the MIT License."

## Patches

Apply the four patches in order. 0002 and 0004 touch neighbouring lines of the same file, so the
series is verified by reconstruction (take `utils.py` and `src/models/LiteLLMModel.py` from the
pinned commit, apply 0001 to 0004, compare with the working tree), not by reverse-checking each
patch.

| Patch | What it changes | Why it is needed | Restores upstream |
|---|---|---|---|
| `0001-gateway-model-name` | the model loader accepts names that start with `openai/` and sends them through LiteLLM to `OPENAI_BASE_URL` | the released loader accepts only names containing "azure" or "qwen" | use an `azure/...` name |
| `0002-effort-medium-always-sent-timeout` | on the `openai/` path, `reasoning_effort` is always sent (`ARK_REASONING_EFFORT`; unset or empty means medium) | ARK passes `enable_thinking=False` on every step, so no effort would be sent; the comparison fixes it at medium | the `azure/` path is unchanged |
| | `ARK_LLM_TIMEOUT` replaces the fixed 30 s request timeout | a reasoning model at medium effort can exceed 30 s, and one timed-out call fails the whole question | unset (30 s) |
| `0003-select-instances-by-harbor-index` | `ARK_INSTANCE_INDICES="i,j,k"` selects positions of the split, in the given order | position i is benchmark instance i, so a record joins the coding agent's trial by id and a sample drawn in advance decides what runs | unset (the whole split) |
| `0004-declare-tool-choice-for-gateway-model` | `tool_choice` is declared to LiteLLM as an allowed parameter on the `openai/` path | LiteLLM's parameter table has no entry for the backbone's model id and refuses `tool_choice` locally, so every question fails before a request is sent; `drop_params` would remove the parameter silently and change the method | reverse the patch |

## Operating point

Appendix A.2 of the ARK paper gives n = 3 parallel agents and T_max = 20 steps. The CLI default of
`--max_steps` is 30 and the default of the configuration class is 10, so the run passes
`--number_of_agents 3 --max_steps 20` explicitly. Global search is BM25, the default; the optional
embedding search and the fine-tuned Qwen3-8B variant stay off. No auxiliary model is used.

The model is named `openai/responses/<backbone model>`. The backbone refuses function tools
together with a reasoning effort on chat completions (HTTP 400); LiteLLM's `responses/` bridge sends
the Responses API with effort medium, `tool_choice: required` and ARK's tools unchanged.

## What to prepare

1. The clone at the pinned commit with the four patches, and its Python 3.14 environment
   (`requirements.lock`).
2. STaRK-PrimeKG data, as the ARK README describes: the raw graph converted with
   `preprocessing/prime_to_parquet.py` to `data/graphs/prime/{nodes,edges}.parquet`, and the PRIME
   question folder at `data/qa/prime` (`stark_qa/stark_qa.csv`, 11,204 rows, sha256
   `a27e5d63da6044e562e33bc94e37f41e076f2cb4142d6adc370a0981c5ee6f16`; `split/test.index`, 2,801
   lines, sha256 `424d99e7d0ec209ad37361da14b63970d6c3bff27369f597cf3aec6cc28dbb76`).
   Instance i of the benchmark is the i-th line of `test.index`.
3. The BM25 index `data/graphs/prime/index` (about 85 MB). ARK creates it the first time the graph
   is loaded (`Graph` in `src/core/graph.py`); do this once on the host, because the clone is
   read-only inside the sandbox. No model is involved in steps 2 and 3, and no GPU is needed.
4. For scoring: the materialized benchmark instances (`STARK_INSTANCES`, default
   `$COMPARE_WORK/instances/stark/_cmp/variables`) and an interpreter with `torch` and `torchmetrics`.

## How a sandboxed run is started

`python -m compare sota run ark stark --name <name>` does the following; the same lines work by hand
from the repository root (`. compare/env.sh` first; `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `SIDECAR_IMAGE` are
exported). `R` is the run folder, where the usage meter and the egress proxy also write
their logs.

    R="$COMPARE_WORK/runs/stark/<name>"
    bash sota_agents/ark/prepare.sh --benchmark stark --ids ids.json --out "$R"
    HARBOR_SANDBOX=1 PROXY_SANDBOX_BIND="$DOCKER_BRIDGE_IP" PROXY_SANDBOX_CIDR=172.17.0.0/16 \
    HARBOR_MOUNTS="$(tr '\n' ' ' < "$R/mounts.txt")" \
      bash compare/metering/probe.sh stark <name> "" \
      "bash $PWD/sota_agents/ark/run.sh --benchmark stark --ids ids.json --out $R"

The sandbox forwards only the endpoint and proxy variables, so `prepare.sh` writes every other
setting (`AGENT_DIR`, `AGENT_VENV`, the model names) to `$R/run.env`, which `run.sh` reads.

## Settings

- `BACKBONE_MODEL` is the name under which the endpoint serves the backbone; `run.sh` passes it to
  ARK as `openai/responses/<name>`. LiteLLM decides by the model name which request parameters it
  accepts (the reason for patch 0004). With the pinned LiteLLM version the request has the same
  shape for `gpt-5.6-sol` and for a name LiteLLM has no entry for: the Responses API with
  `reasoning: {effort: medium, summary: auto}`, `tool_choice: required` and ARK's tools unchanged.
  With another LiteLLM version, read the first metered calls against the checks below.
- `STARK_INSTANCES` is the folder of the materialized benchmark instances, read by `score.py`
  (default `$COMPARE_WORK/instances/stark/_cmp/variables`).
- `run.sh` fixes `ARK_REASONING_EFFORT=medium`, `ARK_LLM_TIMEOUT=600` and the command line; these
  are not settings.

## Sandbox and gold answers

ARK's loader reads `answer_ids` from `stark_qa.csv` and `main.py` copies them into every record.
`prepare.sh` writes a copy of the question file in which every `answer_ids` is empty and the
sandbox mounts it over the real one, so the answer key of the 11,204 queries never enters the
sandbox and the records carry `"answer_indices": []`. The clone is read-only except the index
folder (the search library takes a lock file) and the results tree. The network is closed: the
benchmark is a closed-corpus retrieval task. `USER` and `TORCHINDUCTOR_CACHE_DIR` must be set where
the agent runs, because `torch` asks for the user name at import and a container has none.

## State and order

Questions are independent. `main.py` skips a query whose record file exists, so a run into the same
output folder resumes, and runs on disjoint ids may share one results tree.

## Checks against silent errors

- Both operating-point flags are on the command line. Without `--max_steps 20` the run uses 30.
- The model name carries the `responses/` segment. Without it every call with tools fails with
  HTTP 400, each question is recorded as an error and the run still ends normally.
- Every metered call carries reasoning effort medium and `tool_choice: required`.
- `METER_STRIP_KEYS` is not set where the run is started. The usage meter would remove the
  listed request keys before it forwards a call, while its log shows the request as the agent
  sent it; `prepare.sh` refuses a run that has it.
- `main.py` logs a failed question as an error and moves on without a record, and still ends with
  status 0. `run.sh` therefore compares the record files with the requested ids, lists the
  questions without a record and exits 6; a run started again under the same name attempts only
  those. `score.py` reports `n_missing_records` and scores a question without a record as zero.
- An agent that submits no node yields an empty ranking, which scores zero (`n_empty_submissions`
  in the aggregate).
- Inside the sandbox, `NO_PROXY` must contain the address of the usage meter. Otherwise the client
  sends model calls to the egress proxy, which answers 403, and no call is metered.
- `run.sh` uses `pipefail`: its last command is a pipe, and without it the exit status would be
  that of the filter and not of ARK.
- `score.py` asserts for every instance that the query id of the instance equals
  `test.index[i]`; a different `test.index` changes which question an id means.
- The evaluator is sensitive to the `torchmetrics` version (the benchmark folder explains how it
  keeps the four metrics correct); score both agents in the same environment.
