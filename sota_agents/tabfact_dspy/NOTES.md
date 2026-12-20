# CoT + MIPROv2 (DSPy): deployment notes

## The agent

`tabfact-prompt-optimization` (https://github.com/xiaodu0123/tabfact-prompt-optimization, MIT)
studies instruction optimization for table-based fact verification. The configuration the paper
compares against is its strongest SciTab entry: the `cot` module (a plain `dspy.ChainOfThought`,
one call per claim, no tools) with an instruction optimized by MIPROv2. The module binds no
function tools, so it stays on the chat-completions API.

## Patches (against commit `df4beb245b57`; there is no 0003)

| patch | file | what it changes | why | restore upstream |
|---|---|---|---|---|
| `0001-lm-escape-hatch.patch` | `scripts/utils.py` | Adds one branch to `create_lm`, taken only when `TABFACT_LM_BASE_URL` is set: an OpenAI-compatible endpoint with `TABFACT_LM_MODEL`, `TABFACT_LM_API_KEY`, `TABFACT_LM_MAX_TOKENS`. | Every upstream branch names a fixed model, and the OpenAI ones pin `api.openai.com`. `temperature=1.0` and `max_tokens` are forced by the backbone: DSPy's default temperature is 0.0, which the backbone refuses, and DSPy enforces a token floor for reasoning models. | leave `TABFACT_LM_BASE_URL` unset |
| `0002-scitab-data-path.patch` | `config/config.yaml` | The three SciTab paths point at `data/scitab/scitab_test.json`. | The config ships placeholders and no data. | revert the file |
| `0004-reasoning-effort-medium.patch` | `scripts/utils.py` | The new branch sends `reasoning_effort` from `TABFACT_LM_REASONING_EFFORT` (unset = medium). | Both agents of the comparison run at medium effort; upstream sends none. | superseded by 0005 |
| `0005-effort-empty-means-medium.patch` | `scripts/utils.py` | Unset or empty both mean medium, and the parameter is always sent. | With 0004 alone, an explicitly empty value omits the parameter, and a run proceeds at the endpoint default with nothing recording it. | none inside the branch (`TABFACT_LM_REASONING_EFFORT=low\|high` changes the value) |

`0005` rewrites lines of `0004`, so the series cannot be reverse-checked patch by patch. Verify a
clone by rebuilding the two files from the pinned commit plus the four patches and comparing bytes;
`run.sh` additionally greps for the two lines that carry the behaviour.

## Operating point

- **Optimizer build** (`build_program.sh`): upstream `optimise.py --module cot --dataset hybrid
  --optimiser miprov2 --num_threads 1 --seed 0` with the repository's defaults (`auto_mode medium`).
  The optimization is instruction-only: the built program has no demonstrations. Upstream fits the
  instruction to each model and does not release the one fitted to its published backbone, so the
  build is part of the method. It is a model step of several hundred calls; the instruction
  proposer is the task model. `program/optimised_program.json` is the program the paper
  evaluates; `run.sh` uses it unless `TABFACT_PROGRAM_DIR` names another build. On another backbone
  the instruction has to be rebuilt.
- **Evaluation** (`run.sh`): upstream `eval.py --module cot --dataset scitab --split test
  --load_path <program>`, 4 threads, a fresh DSPy cache in the run folder.
- **Cleaned inputs.** The upstream README states "We cleaned SciTab data by removing the special
  tags in the claims and tables", and `process_scitab.py` expects "the cleaned SciTab data"; the
  cleaning code is not shipped, only its output, the 80 SciTab rows inside `data/hybrid/`.
  `scitab_clean.py` reconstructs the step: upstream's own token list (from its sibling script
  `process_mmsci.py`) and its whitespace rule with `re.ASCII`, which is needed to reproduce the
  shipped rows (interior non-breaking spaces are kept). `scitab_clean.py --self-test` proves it:
  320 of 320 fields of the 80 rows reproduce and all 80 are fixpoints. The optimizer was fitted on
  cleaned text, so build and evaluation use one pipeline. Labels and ids are never touched. Over
  the 1,224 rows the cleaner changes 1,033 rows and 199 claims. The coding agent keeps the
  benchmark's tagged text; the two agents therefore differ on input text.

## Data to prepare

- `data/scitab/scitab_test.json` in the clone: SciTab's `dataset/sci_tab.json` (1,224 rows) from
  https://github.com/XinyuanLu00/SciTab at the commit the benchmark folder pins. Its fields are
  what `utils.load_examples` reads. SciTab ships one file, so the three config paths name it; only
  `--split test` is used and nothing is optimized against it.
- The same file as the scorer's gold, outside the clone: `SCITAB_GOLD`, default
  `$COMPARE_WORK/datasets/scitab/sci_tab.json`. The benchmark's materialize step keeps its download
  of this file at `$COMPARE_WORK/instances/scitab/_cmp/_source_cache/sci_tab.json`: copy it to the
  default location or point `SCITAB_GOLD` at it, for `run` (`--env SCITAB_GOLD=<file>`) and for
  `score` (exported in the shell). `check_overlap.py` asserts that the two copies agree row for row
  on id, claim and label.
- `data/hybrid/hybrid_train.json` and `hybrid_dev.json` come with the clone.

## Overlap with the optimizer's data

MIPROv2 optimizes on `hybrid_train`, 40 rows of which are among the 1,224 SciTab claims;
`hybrid_dev` (loaded by `optimise.py`, not used) holds 40 more. `scitab_overlap_ids.json` lists the
80; `check_overlap.py` recomputes the list from the data before every run. `run.sh` splits each
run's results, and `score.py --subset nonoverlap|overlap` scores the parts. The 429-row test
portion of the agent's paper (`benchmarks/scitab/paper_test_split_429.json`) contains none of the
80; `score.py` reports the run's accuracy on that portion as the column `paper_test_429`.

## Settings

`run.sh` reads these variables; `python -m compare sota run ... --env NAME=VALUE` passes one.

| variable | default | meaning |
|---|---|---|
| `TABFACT_THREADS` | 4 (the paper's setting) | `--num_threads` of `eval.py` |
| `TABFACT_PROGRAM_DIR` | `program/` of this folder | the folder with `optimised_program.json` |
| `SCITAB_GOLD` | `$COMPARE_WORK/datasets/scitab/sci_tab.json` | the benchmark's raw file (host only) |
| `COMPARE_SANDBOX` | `compare/metering/harbor_sandbox.sh` | the sidecar wrapper |

Set by the user: `SIDECAR_IMAGE` (`compare/metering/README.md`). The environment's interpreter
must not be the system Python of the host: the folder it lives in (`sys.base_prefix`) is mounted
into the container at the same path.

The optimizer build is not a command of the runner. Start it through the metering wrapper, from
the repository root, with the endpoint variables and `SIDECAR_IMAGE` set:

    . compare/env.sh
    PROXY_SANDBOX_BIND=$DOCKER_BRIDGE_IP PROXY_SANDBOX_CIDR=172.17.0.0/16 \
    bash compare/metering/probe.sh scitab miprov2_build "" \
      "AGENT_DIR=$COMPARE_AGENTS_DIR/tabfact_dspy AGENT_VENV=$COMPARE_AGENTS_DIR/tabfact_dspy/.venv \
       bash $COMPARE_REPO/sota_agents/tabfact_dspy/build_program.sh --out $COMPARE_WORK/runs/scitab/miprov2_build"

The program is then in `$COMPARE_WORK/runs/scitab/miprov2_build/program/<model>/cot/miprov2_hybrid/`.

## Sandbox and order

The run takes place in the egress-control sidecar with four mounts (`scripts/` and the Python
environment read-only, the interpreter the environment links to, the run folder). The clone's
`data/` is not mounted. The subset file carries the labels of its own rows, because
`utils.load_examples` builds the reference answer from `label`; the model's inputs are claim,
table and caption only, and the `cot` module executes no model-written code. Instances are
independent; nothing is order-dependent.

## Checks that catch a silently wrong run

- **`input_pipeline_verdict`** in the score summary must start with `cleaned`. `RAW INPUTS` means
  the run fed tagged rows (the scorer then refuses those entries and exits with status 3);
  `MISALIGNED` means the results do not belong to the recorded rows.
- **`n_refused_alignment`, `n_error`, `n_disagree_with_eval_py_is_correct`** should be 0. An entry
  whose program raised is counted wrong.
- **Fresh DSPy cache.** `DSPY_CACHEDIR` points into the run folder and the run refuses an existing
  one. With a reused cache, calls are answered from disk: the meter records fewer calls and the
  cost is understated.
- **Results path.** The program is copied to `inputs/models/<model>/cot/miprov2_hybrid/` so that
  upstream derives the results folder `<model>/cot/miprov2_hybrid`; a results folder ending in
  `unknown` means the program was loaded from elsewhere.
- **Effort.** `effort_audit.json` must report that every metered call carried `medium`.
- **A running accuracy of exactly 0 or 1 throughout** is the pattern of a run whose calls all
  failed or never happened; check the number of metered calls (one per instance).
- **Model name handling.** DSPy and litellm apply rules by model name (token-limit parameter,
  temperature for reasoning models). Every request must carry `temperature: 1.0` (the endpoint's
  default), `max_completion_tokens: 16000` and `reasoning_effort: medium` (`req_params` in the meter's
  `usage.jsonl`); check one recorded request against these three values before a full run.
- **A plain `--module cot` run without `--load_path`** is upstream's CoT baseline, not this agent.
