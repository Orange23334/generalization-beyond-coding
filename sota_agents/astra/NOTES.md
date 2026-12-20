# ASTRA on SSTQA (Chinese split): deployment notes

## The agent

ASTRA (Adaptive Semantic Tree Reasoning Architecture, arXiv:2604.08999) answers questions over
semi-structured tables. For each table it asks the model to rebuild the table as a tree (three
prompts: header normalisation, hierarchy definition, final JSON tree; the tree is cached per table
by content hash) and evaluates the quality of that tree. For each question it then produces two
independent answers: a textual one (embedding-assisted retrieval of relevant tree paths, model-based
path selection, a final answer in brackets) and a symbolic one (model-written Python executed over
the tree). The headline configuration of the paper, Adaptive Selection, adds a small selector model
that is shown the table, the question and both answers and picks one.

The code is the authors' release, `https://github.com/zjukg/ASTRA` at commit
`b12d12a5e9fe011d46c2943adde75d96b3982d61`. The repository states no license.

## Patches

The three patches are applied in this order. Each switch leaves upstream behaviour untouched when
its variable is unset.

| Patch | What it changes | Why it is needed | Restores upstream |
|---|---|---|---|
| `0001-embedding-endpoint-env-sstqa-split-omit-temperature` | `ASTRA_OMIT_TEMPERATURE=1` drops the explicit temperature of every chat call | the backbone accepts only its default temperature and rejects any other value | unset |
| | `ASTRA_TIMEOUT_MS` replaces the client's fixed 30 s request timeout | a table-to-tree call on a reasoning model runs longer than 30 s; a timed-out table loses every question on it | unset |
| | `ASTRA_CACHE_ROOT` moves the tree cache out of the clone | trees are keyed by table content only, so runs on different models must not share a cache; the clone is mounted read-only | unset |
| | `ASTRA_SSTQA_SPLIT` selects the split folder (default `SSTQA-zh`, as upstream) | not needed for this row; kept because the series was written with it | unset |
| | `ASTRA_EMBEDDING_MODEL_NAME`, `_BASE_URL`, `_API_KEY` pass TreeQA's existing OpenAI-compatible embedding mode through the CLI; `ASTRA_MAX_TOKENS` lowers the output cap | not used for this row: they must stay unset (see the checks below) | unset |
| `0002-reasoning-effort-env` | `ASTRA_REASONING_EFFORT` sends `reasoning_effort` with every chat call | the comparison fixes the effort at medium for both agents and sends it explicitly | unset or empty (nothing is sent) |
| `0003-default-str-for-datetime-cells` | `json.dumps(..., default=str)` at three call sites | 29 of the 102 workbooks of the Chinese split hold datetime cells; without the patch the first question on each of these tables fails after its tree has been cached, and the failure leaves no record | reverse the patch |

Patch 0002 depends on 0001: its context contains a line that 0001 adds. Because of that, a
per-patch reverse check cannot tell whether 0001 is applied once 0002 is in. Verify the series by
reconstruction: take `astra_config.py`, `model_clients.py`, `tableqa.py` and `treeqa.py` from the
pinned commit, apply the three patches in order and compare with the working tree.

## Operating point

- Configuration: Adaptive Selection (Table 2 of the ASTRA paper reports textual reasoning, symbolic
  reasoning, Adaptive Selection and an oracle; Adaptive Selection is the headline).
- Path-retrieval embedding: Multilingual-E5-Large, named in the implementation details of the
  paper. The code takes any sentence-transformers path through `ASTRA_EMBEDDING_MODEL_PATH` and
  names no default.
- Split: the Chinese split. The paper does not name the language; the released loader, prompts and
  judge are Chinese and only the Chinese file carries the question type and difficulty fields.
- CLI: `tableqa.py --dataset sstqa --start-index i --end-index i --model-name-table2tree <backbone>
  --model-name-treeqa <backbone>`; everything else at its default (LLM-based tree construction,
  normal mode, embedding retrieval on, tree quality evaluation on).
- Selector: the prompt of the released `llm_select.py`, read from the clone and pinned by hash, with
  the client call of the release (`generate(prompt, temperature=0.7)`; the temperature is dropped
  by `ASTRA_OMIT_TEMPERATURE=1`). Answer A is the symbolic answer and answer B the extracted
  textual answer; "A" anywhere in the upper-cased reply picks A, anything else picks B.
- Judge: the prompt of the released `evaluate.py::llm_judge` on gpt-5, the judge model the paper
  states. The prompt lives in `benchmarks/sstqa_zh/_astra_judge_zh.py`, so the coding agent is
  graded by the same instrument.
- Backbone settings: reasoning effort medium, no temperature, request timeout 600 s.

## What to prepare

1. The clone at the pinned commit with the three patches applied, and its Python 3.11 environment
   (`requirements.lock`).
2. The Chinese split with labels: `test.jsonl` and `table/*.xlsx` (102 workbooks). It ships in the
   ASTRA repository under `dataset/SSTQA-zh`; copy it to `$COMPARE_WORK/datasets/sstqa_zh` or set
   `SSTQA_SOURCE_ROOT`. `prepare.sh` checks the sha256 of `test.jsonl`. Instance ids are row indices
   of this file, the same ids the benchmark folder uses.
3. The sentence-transformers snapshot of `intfloat/multilingual-e5-large` in the Hugging Face cache
   (`HF_HOME`), or anywhere with `ASTRA_E5_PATH` pointing at it. The run itself is offline.
4. Optionally the `cl100k_base` file of tiktoken in `ASTRA_TIKTOKEN_CACHE`, so that ASTRA's token
   bookkeeping does not try to download it.
5. For scoring: `benchmarks/sstqa_zh/_astra_judge_zh.py`, the module with the Chinese judge prompt.
   It is not included in the repository (see the benchmark's README) and must be present before
   `score.py` runs.

`prepare.sh` runs on the host and writes the copy of the dataset whose labels are blanked, the list
of mounts for the sandbox and the settings `run.sh` reads. `run.sh` runs inside the sandbox.

## How a sandboxed run is started

`python -m compare sota run astra sstqa_zh --name <name>` does the following; the same lines work by
hand from the repository root (`. compare/env.sh` first; `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `SIDECAR_IMAGE` are
exported). `R` is the run folder, where the usage meter and the egress proxy also
write their logs.

    R="$COMPARE_WORK/runs/sstqa_zh/<name>"
    bash sota_agents/astra/prepare.sh --benchmark sstqa_zh --ids ids.json --out "$R"
    HARBOR_SANDBOX=1 PROXY_SANDBOX_BIND="$DOCKER_BRIDGE_IP" PROXY_SANDBOX_CIDR=172.17.0.0/16 \
    HARBOR_MOUNTS="$(tr '\n' ' ' < "$R/mounts.txt")" \
      bash compare/metering/probe.sh sstqa_zh <name> "" \
      "bash $PWD/sota_agents/astra/run.sh --benchmark sstqa_zh --ids ids.json --out $R"

The sandbox forwards only the endpoint and proxy variables, so `prepare.sh` writes every other
setting (`AGENT_DIR`, `AGENT_VENV`, the model names) to `$R/run.env`, which `run.sh` reads.

## Settings

- `BACKBONE_MODEL` and `SMALL_MODEL` are the names under which the endpoint serves the backbone
  (table-to-tree and TreeQA) and the selector model; `JUDGE_MODEL` (default `gpt-5`;
  `SSTQA_JUDGE_MODEL` overrides it) is the name of the judge model, read by `score.py`.
- Locations, read by `prepare.sh` from the environment in which the run is started:
  `SSTQA_SOURCE_ROOT`, `HF_HOME`, `ASTRA_E5_PATH`, `ASTRA_TIKTOKEN_CACHE` (see "What to prepare").
  `score.py` reads `SSTQA_SOURCE_ROOT` and `AGENT_VENV`.
- `SSTQA_REASONING_EFFORT` is the effort of table-to-tree and TreeQA (default `medium`; explicitly
  empty sends none). The sandbox does not forward it: pass it with
  `run --env SSTQA_REASONING_EFFORT=<value>`. The selector always sends `medium`.
- `run.sh` fixes `ASTRA_TIMEOUT_MS=600000`, `ASTRA_OMIT_TEMPERATURE=1`, `ASTRA_SSTQA_SPLIT=SSTQA-zh`
  and the command line; these are not settings.

## Sandbox and gold answers

ASTRA executes model-written Python (`exec` in `treeqa.py`) with a keyword filter as its only
guard. It therefore runs in the sidecar sandbox with the network closed (the benchmark is a
closed-corpus one and its labels are downloadable). The dataset loader
reads the label of each row, but only prints it and copies it into the record; no prompt contains
it. The run is given a copy of `test.jsonl` with every label blanked, the clone's own `dataset/`
folder is covered by an empty folder, and the scorer reads the labels on the host.

## State and order

A table's tree is built by the first question that reaches the table and reused for every later
question on it. The answers therefore depend on which tree was built, not on the order of the
questions. The run is resumable (one record file per instance; an instance with a record is
skipped). The paper's setting processes the ids one after another with one tree cache; with parallel
workers, give each worker its own tree cache, and a table that two workers reach is then built
twice. Use a fresh `tree_cache` per backbone model. The selector writes its picks
by appending, so it runs once per output folder.

## Checks against silent errors

- `ASTRA_EMBEDDING_MODEL_NAME`, `ASTRA_EMBEDDING_BASE_URL` and `ASTRA_EMBEDDING_API_KEY` are unset.
  Setting the name switches path retrieval from the local model to an embedding endpoint without
  any message. `prepare.sh` and `preflight_inside.py` refuse when one of them is present.
- The embedding snapshot loads offline and returns 1,024 dimensions. A failed embedding call inside
  TreeQA is not reported as an error.
- Patch 0003 is applied (three call sites carry `default=str`). Without it a cold-cache run loses
  one question per workbook with datetime cells, 29 of 764, with no error.
- `ASTRA_TIMEOUT_MS=600000` is set before the first call. A timed-out request is still billed, and
  every question on that table is recorded without an answer.
- Every requested id has a record file after the run (`run.sh` exits 6 otherwise). A question that
  failed is absent from the records rather than wrong, so an accuracy is read together with the
  number of records.
- Results files are named by row range and a timestamp with minute resolution; two runs of the same
  id started in the same minute overwrite each other. One output folder per run avoids this.
- `METER_STRIP_KEYS` is not set where the run is started. The usage meter would remove the
  listed request keys before it forwards a call, while its log shows the request as the agent
  sent it; `prepare.sh` refuses a run that has it.
- Every metered call carries `reasoning_effort: medium`, and the backbone model in the usage log is
  the expected one for the tree and question-answering calls and the small model for the selector.
- The scorer runs with the agent's Python environment. An interpreter without the `openai` package
  cannot call the judge; `sstqa_zh_score.py` refuses in that case instead of returning ungraded rows.
- The judge prompt in the benchmark folder equals the f-string of `evaluate.py::llm_judge` at the
  pinned commit (sha256, first 16 hex digits: `9977f1279f517010`); the selector prompt hashes to
  `7170d996868561a2` (`sstqa_zh_select.py --print-sha`).
- Grading is sampled, because the judge model accepts no temperature: grading the same answers again
  can move the score by a few instances.
- The released parse rule of the judge counts "不正确" and "incorrect" as correct, because it tests
  for the substrings "正确" and "correct". The scorer parses strictly and reports in
  `aggregate.json` how many rows the released rule would have changed.
