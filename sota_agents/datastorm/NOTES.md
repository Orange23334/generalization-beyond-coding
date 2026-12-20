# DataSTORM on InsightBench: notes

## The agent

DataSTORM (Stanford Open Virtual Assistant Lab, https://github.com/stanford-oval/DataSTORM, Apache-2.0) is a
deep-research agent over databases and the web. For InsightBench it runs a tree search over SQL: a planner
poses questions, a SQL agent (LangGraph, structured-output calls, no native tool calls) turns each question
into PostgreSQL queries against the instance's table or tables, some questions are routed to web search, and
the summaries of the follow-up nodes of the tree are the predicted insights. The recipe pins commit
`29ba2031290e40a388ce548582d4e43bbac05d72` and applies five patches.

`datastorm_run.py` re-implements the released InsightBench driver
(`eval/insight_bench_ablation/run_datastorm_ablation.py`, baseline configuration) for one instance per
subprocess; `insightbench_pg_load.py` builds the database and the domain files that the release does not
ship; `score.py` grades the records with the benchmark's evaluator.

## Patches

Apply in the listed order with `git apply`. Each file starts with a note on the origin and license of the
patched code.

| patch | what it changes | why | restoring upstream behaviour |
|---|---|---|---|
| `0001-env-switches-endpoint-model-cache` | `sql_utils.py`: the PostgreSQL connection is read from `DATASTORM_PG_HOST`, `_PORT`, `_USER`, `_PASSWORD`. `langfuse_llm.py`: `DATASTORM_MODEL_OVERRIDE` routes every call to one model; `DATASTORM_REASONING_EFFORT` pins the effort; `DATASTORM_DISABLE_LLM_CACHE=1` turns the Redis prompt cache off. | Upstream hard-codes `127.0.0.1:5432` and the role `select_user`. Several call sites name `gpt-5` or `gpt-4o` in code instead of taking the command-line model, so on another endpoint they fail or run on another model. A Redis on the host can hold another run's outputs. | Leave the four variables unset. |
| `0002-effort-fail-closed-medium` | The reasoning effort is always sent; an unset `DATASTORM_REASONING_EFFORT` means `medium`. | Upstream's rule sends `minimal` for a model id without a dotted `gpt-5.N` version, which the backbone endpoint rejects, and a missing variable would otherwise leave the effort to the endpoint's default without any record. | Not switchable: set `DATASTORM_REASONING_EFFORT` to the wanted value; an explicitly empty value omits the field. |
| `0003-gold-isolation-literal-eval-offered-actions-only` | `agent.py`: action arguments are parsed with `ast.literal_eval` instead of `eval`, and the router ends the episode when the model names an action that was not offered in that turn. | Upstream routes any action name the model emits, so an unoffered name reaches a node that runs model text as code inside the orchestrator process. | `available_actions=None` keeps upstream routing; the literal parse is unconditional. |
| `0004-lazy-docker-client-in-the-sandbox-runner` | `sandbox_runner.py` creates the Docker client on first use, not at import. | Inside the sidecar there is no Docker socket. The import fails on the first database query, the tree search catches the failure and continues, and the run finishes on zero data retrievals. Python execution is off for InsightBench domains, so the client is never needed. | None needed: with a Docker daemon present the behaviour is unchanged. |
| `0005-get-llm-omits-temperature-for-gpt5` | `get_llm` does not pass a temperature for gpt-5-family model names. | Same rule as the agent's own `lm.py` for these models. For this benchmark the change is inert on the wire, because every consumer of `get_llm` sets the temperature to 1.0 for a `gpt-5` name before sending. | Use a model id that does not contain `gpt-5`. |

Patch 0005 is cut as an increment over 0001 and 0002, so the five files apply in order on a clean checkout.

## Operating point

The settings are those of DataSTORM's released InsightBench driver, baseline configuration, not the
defaults of the command-line entry script: `--first_level_questions 2 --max_tree_depth 6
--each_level_population_control_num 3 --max_global_insights 30 --expansion_max_questions 5 --no_warm_start
--skip_final_article --disable_graphs --disable_upload_to_azure`. The DataSTORM paper describes this search
shape in its InsightBench setup (Section 4.1). As in the driver, the graded insights are the summaries of
all follow-up nodes, in tree order, each rewritten by one model call with the driver's prompt and decoding
parameters (`max_tokens=4000, temperature=0, top_p=0.9`).

What differs from the published run is listed under `deviations` in `recipe.yaml`. The two that matter most:
the backbone and effort (`BACKBONE_MODEL` at `medium` on every call, where the published run used `gpt-5`
at `minimal`), and the rewrite model (`SMALL_MODEL` instead of `gpt-4o`). The agent is given the analysis
goal as the topic and DataSTORM's own "database description is not provided" sentence; the dataset
description is withheld from both agents of the comparison.

## Services and data to prepare

1. **Clone staging (once).** `results/insight_bench/` in the repository holds the authors' predictions and
   scores, which embed the gold insights, and the orchestrator's working directory is the clone. Move the
   folder out (`prepare.sh` prints the command and refuses to continue while it is there). No
   `secrets.toml` may exist in the clone: the code loads it into the environment and it would replace the
   metered endpoint.
2. **PostgreSQL.** DataSTORM queries "per-instance tables loaded into a Postgres database named
   insight_bench". A private cluster keeps this apart from any other database on the machine:

       initdb -D "$COMPARE_WORK/services/insightbench_pg"
       pg_ctl -D "$COMPARE_WORK/services/insightbench_pg" \
              -o "-p 5439 -c listen_addresses=127.0.0.1 -c unix_socket_directories=$COMPARE_WORK/services/insightbench_pg" start
       createdb -h "$COMPARE_WORK/services/insightbench_pg" -p 5439 insight_bench

   Then load the tables of the instances to run (flag numbers are instance id + 1):

       AGENT_DIR=... DATASTORM_PG_HOST="$COMPARE_WORK/services/insightbench_pg" DATASTORM_PG_PORT=5439 \
         "$AGENT_VENV/bin/python" insightbench_pg_load.py --only 2,5,12      # or --all

   The loader reads the same CSV files the coding agent's tasks stage, infers column types with pandas,
   writes the domain folder `datatalk_domains/insight_bench/insight_bench_<n>/` into the clone and grants
   each dataset's tables to its own role `ds_flag_<n>`. `DATASTORM_PG_SOCKET_DIR`, `DATASTORM_PG_PORT` and
   `DATASTORM_PG_ADMIN` change the socket directory, the port and the administrative role that
   `prepare.sh` uses; it reads them from the caller's environment. The cluster above accepts local
   connections on its socket without a password, and the run
   passes none: `DATASTORM_PG_PASSWORD`, which patch 0001 reads, does not reach the sidecar.
3. **Tokenizer file.** The agent tokenizes every SQL result with tiktoken's `o200k_base`. `prepare.sh`
   copies the file from a local tiktoken cache (`$COMPARE_WORK/services/tiktoken_cache`, `TIKTOKEN_CACHE_DIR`
   or the default cache in the temporary directory) after checking its hash, and prints the command that
   fetches it when no copy is found.
4. **Web search.** `SERPER_API_KEY`. The benchmark's run policy opens the web for this row, and the egress
   proxy runs in the open mode (every host allowed and logged), the network of the coding agent's task.
5. **Judge.** `score.py` needs an endpoint that serves the benchmark's judge model (gpt-4o, with
   log-probabilities) in `OPENAI_BASE_URL` / `OPENAI_API_KEY`; `JUDGE_MODEL` or
   `INSIGHTBENCH_JUDGE_MODEL` names the model on that endpoint.
6. **Environment.** Python 3.11 from `requirements.lock`, at `<clone>/.venv` (or `AGENT_VENV`).
7. **Settings.** `DATASTORM_MODEL` and `DATASTORM_REWRITE_MODEL` (defaults `BACKBONE_MODEL` and
   `SMALL_MODEL`) are read by `prepare.sh` on the host, which writes every setting of the run into
   `<out>/inputs/env.sh`; export them before `run`, or pass them with `run --env NAME=VALUE`.
   `prepare.sh` refuses when `METER_STRIP_KEYS` is set, because the usage log would then show an
   effort the endpoint did not receive.

## How a run is put together

`prepare.sh` runs on the host. It checks the patches and the database, resolves the goal of every requested
instance through the benchmark's adapter and writes `<out>/inputs/` (the instance card with `instance`,
`flag` and `goal` only, a gold-free stand-in adapter, the resolved settings) and `<out>/mounts.txt`.
`run.sh` then runs the import preflight and `datastorm_run.py`. `run.sh` executes inside
the egress-control sidecar with exactly the mounts of `mounts.txt`: the clone read-only, the interpreter,
this folder, the database socket, the run directory, and writable overlays for the five files and folders
the code writes at the repository root. The sidecar admits only the usage meter and the egress proxy.
Started directly on the host, `run.sh` calls `prepare.sh` itself and uses the cluster's socket directory.

## Order dependence

None. Each instance is an independent subprocess with its own database role and results folder, so
instances can be resumed (`--resume` re-runs an instance whose record is not a success and keeps the old
record beside it) and run in parallel in separate run directories.

## Checks against silent failures

- **A finished record without data.** The tree search catches a failed retrieval, logs `Skipping failed
  query` and continues. Read `stdout.log` of an instance for that line, and check that `n_nodes` and
  `n_insights_raw` in `record.json` are not near zero. The import preflight in `run.sh` covers the three
  known causes (tokenizer download, read-only log files, Docker client at import).
- **Web search silently off.** Without `SERPER_API_KEY` the agent builds no search client and
  `record.json` shows `web_mode: none`; a correct run shows `web_mode: serper`.
- **Wrong model on some calls.** Check the usage log: every call of the tree must name the backbone model
  with `reasoning_effort: medium`. A meter that strips request parameters before forwarding must not strip
  `reasoning_effort`.
- **Calls that bypass the meter.** A `secrets.toml` in the clone, or `LANGFUSE_*` variables, redirect or
  duplicate traffic; `prepare.sh` and the runner refuse or remove them.
- **Rewrite refusals.** The rewrite step sends the released decoding parameters; an endpoint may refuse
  `temperature 0` or `top_p`. The runner then applies the agent's own rule for gpt-5-family models and
  records it in `rewrite_param_adjustments`. A record is a success only if every raw insight was rewritten;
  three failed instances in a row stop the run (`DATASTORM_MAX_CONSECUTIVE_FAILURES`).
- **Database isolation.** `prepare.sh` requires that `ds_flag_<n>` can read exactly the tables of dataset
  `n` and that the shared role `select_user` can read none. The loader grants and never revokes.
- **Insight budget.** The evaluator grades the first 90 insights of an instance
  (`INSIGHTBENCH_INSIGHT_BUDGET`); the judge and the budget must be the same for both agents.
