# Earth-Agent on EarthBench: notes

## The agent

Earth-Agent (OpenDataLab, https://github.com/opendatalab/Earth-Agent, MIT License) is a ReAct tool-calling
agent (LangGraph `create_react_agent`) over 104 Earth-observation tools in five kits (Analysis, Index,
Inversion, Perception, Statistics), each served as a local MCP server over stdio. The tools are local
numpy/GDAL raster operations; the perception tools that stand for expert vision models look their outputs up
in a table shipped with the repository (`benchmark/model_results.csv`). EarthBench comes from the same
repository. The recipe pins commit `ca1dfaef750654331308a434966d307f1728fd90` and applies three patches.

`earthagent_run.py` re-runs `scripts/langchain_gpt5_autoplan.py` one question at a time;
`earthagent_backbone_shim.py` adapts the model client without editing a file of the agent;
`earthbench_polish.py` is the repository's answer-extraction step; `score.py` scores with the benchmark's
evaluator.

## Patches and the backbone shim

Apply the patches in the listed order with `git apply`.

| change | what it does | why | restoring upstream behaviour |
|---|---|---|---|
| `0001-gdal-create-str-path` | Wraps the output path in `str()` at six `driver.Create(` calls in `Analysis.py`, `Inversion.py` and `Statistics.py`. | The repository pins GDAL 3.4.1, whose Python bindings reject a `pathlib.Path`; without the patch every tool that writes a raster fails and the agent answers from nothing. Not related to the backbone. | None needed: the change is neutral for GDAL versions that accept a path object. |
| `0002-perception-model-results-path` | `Perception.py` reads `benchmark/model_results.csv` relative to the module instead of an absolute path on the authors' machine. | The file is in the repository; with the absolute path every expert-model tool fails on 60 of the 247 questions. | None: the upstream path exists only on the authors' machine. |
| `0003-sm3det-dispatch-from-the-shipped-table` | Adds the missing `SM3Det` branch to the table lookup: exact match on model, image path and text prompt, the row's `result` cell returned as a string. | The pinned commit ships the SM3Det tool and 57 SM3Det rows but no branch, so every call returns `Failed to call model`. The released trajectories of the published runs show SM3Det values that are rows of this table. | Leave the patch out; SM3Det calls then fail as at the pin. |
| `earthagent_backbone_shim.py` | Imported before `langchain_openai`: drops `temperature`, sets `use_responses_api=True`, and flattens all-text response content to a string. | The backbone endpoint accepts only its default temperature and refuses tool binding on chat completions. | `CODEXGEN_BACKBONE_SHIM=0`. |

`EARTHAGENT_REASONING_EFFORT` (default `medium`, also when empty) is sent on every call as the Responses
field `reasoning`.

## Operating point

The run is the Auto-Planning regime of the Earth-Agent paper, as `scripts/langchain_gpt5_autoplan.py` runs
it: the script's system prompt, the query built from the Auto-Planning question, the data directory and the
lettered choices, the five tool servers of `agent/config_gpt5.json.example`, `recursion_limit` 50 and
`max_execution_time` 300, one question at a time. After the agent, the repository's own extraction step
(`process/polish_answer.py`) rewrites the final text into `<Answer>X<Answer>`; every published EarthBench
number passed through this step. Upstream ships it without an endpoint; here it runs on `SMALL_MODEL`.

The differences from the published setup are listed under `deviations` in `recipe.yaml`.

## Services and data to prepare

1. **Environment.** `environment.yml` (conda, Python 3.10, GDAL 3.4.1 from conda-forge, linux-64 builds).
   `AGENT_VENV` is the environment's prefix; `setup` creates it at `<clone>/.venv`.
2. **Rasters.** The benchmark's data (Hugging Face dataset `Sssunset/Earth-Bench`, 16.6 GB, one folder
   `question<N>/` per question). Link it as `benchmark/data` in the clone or set `EARTHBENCH_DATA_DIR`. The
   agent reads the same files the coding agent's tasks stage.
3. **Run image.** `python:3.12-slim`. `image/Dockerfile` builds a variant with libGL and libglib (see the
   checks below); using it is a deviation from the paper's setting.

No model service, index or database is needed: all tools run locally.

## How a run is put together

`prepare.sh` runs on the host: it checks the patches, maps the requested instance ids to question numbers,
writes gold-stripped inputs to `<out>/inputs/` (`strip_gold.py`, from the files the benchmark's adapter
fetched into `$COMPARE_WORK/datasets/earthbench`; `EARTHBENCH_SOURCE_CACHE` names another folder), verifies with the runner's own query
builder that all 248 prompts are unchanged by the stripping (`check_queries.py`), and writes
`<out>/mounts.txt`. `run.sh` must then run inside the egress-control sidecar with exactly those mounts: the
`agent/` folder, the expert-model table, the stripped `question.json` over the clone's copy, the rasters of
the requested questions only, four script files, the conda environment and the run directory. The clone is
never mounted whole, because it contains the scorer's key (`extracted_tool_calls_GT.json`), the answer
whitelist inside `benchmark/question.json` and the released expert trajectories, and the agent's tools open
any path the model names. `run.sh` refuses to start where the key is visible. The benchmark's run policy
gives this row no web access; the sidecar admits only the usage meter and the egress proxy. Scoring runs on
the host afterwards.

`EARTHAGENT_RESUME=1` keeps existing records in `<out>/records` and runs only the missing ids; the runner's
resume does not check whether an existing record succeeded.

Settings. `prepare.sh` reads `EARTHAGENT_MODEL`, `EARTHBENCH_POLISH_MODEL` (defaults `BACKBONE_MODEL` and
`SMALL_MODEL`), `EARTHBENCH_DATA_DIR`, `EARTHBENCH_SOURCE_CACHE` and `EARTHAGENT_RESUME` on the host and writes every setting of the run
into `<out>/inputs/env.sh`; export them before `run`, or pass them with `run --env NAME=VALUE`. It refuses
when `METER_STRIP_KEYS` is set, because the usage log would then show an effort the endpoint did not receive.

## Order dependence

None. Each question starts from an empty tool directory and new tool-server processes, so questions can be
run in any order, resumed, or split over several run directories.

## The expert-model table and the reference answers

`benchmark/model_results.csv` holds precomputed outputs for the expert models (MSCN, RemoteCLIP,
InstructSAM, RemoteSAM, SAM2, SM3Det, ChangeOS). After the patches six model names are served from it;
ChangeOS and ChangeOS_Building_Extraction return `Failed to call model` (their table rows point to rasters
that the release does not contain), and Strip-R-CNN has no rows. The benchmark's reference answers were
produced with the agent's own tools, so on part of the RGB subset the table's rows determine the reference
answer without any image being read. The table is mounted because it is part of the agent as released; a
reader who compares this agent with one that reads the images should keep that in mind.

The repository carries two answer keys (the reference file the official scorer reads, and a whitelist inside
`question.json`). They disagree on some questions. `score.py` scores against the official scorer's key, marks
each instance with `keys_disagree`, and reports the whitelist result beside it. The paper's row uses the
instances on which the keys agree.

## Checks against silent failures

- **Tools that fail on every call.** A raster tool that returns an error on each call (patch 0001 missing)
  or an expert-model tool that returns `Failed to call model` leaves the agent to answer without data, and
  the record is still a success. Look at the tool messages with `status: error` in `record.json`.
- **OpenCV tools.** In `python:3.12-slim` the tools that import `cv2` fail with `libGL.so.1: cannot open
  shared object file`. The paper's setting has this limitation; `image/Dockerfile` removes it.
- **Prompt spelling of SM3Det categories.** The tool's documentation lists five categories with spaces
  (`soccer ball field`) where the table has hyphens (`soccer-ball-field`); the lookup is exact, as in the
  published runs, so the spaced form fails.
- **Effort and route.** Every agent call in the usage log must be a Responses call with reasoning effort
  `medium`; a meter that strips request parameters must not strip the effort.
- **Extraction step.** `polish.json` of each instance records whether a call was made, the parameters sent
  and dropped, and whether the official extractor would have read the answer without the step
  (`branch2_without_polish`). A cap of 50 output tokens on a reasoning model returns empty text; the step
  therefore sends no cap. The step is sampled, not deterministic.
- **Denominator.** The official `calculate_accuracy` skips unanswered questions, which flatters a run that
  failed to answer. `score.py` counts every requested id; compare `n_answered` with `n_sampled` in
  `scores.aggregate.json`.
- **A run of failures.** A systematic error (invalid effort value, refused request shape, changed tool set)
  would otherwise produce a full set of failed records; the runner stops after three failed questions in a
  row (`EARTHAGENT_MAX_CONSECUTIVE_FAILURES`).
