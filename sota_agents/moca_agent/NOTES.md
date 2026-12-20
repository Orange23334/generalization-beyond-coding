# MoCA-Agent: deployment notes

## The agent

MoCA-Agent (https://github.com/UBC-NLP/MoCA-Agent, MIT) is a fixed pipeline for numerical reasoning
over tables and text. One deployment covers two benchmarks of the paper: `financemath` (the
200-question validation split) and `multihiertt` (the 1,044-question development split); both are
native `--dataset` keys of `python -m mocafin.evaluate`. The agent binds no function tools: it emits
Python as text and executes it locally, so it stays on the chat-completions API.

The released repository does not contain the package `agent` that `mocafin/agent.py` imports
`FinCodeAgent` from. The import sits in a try/except, so nothing fails: the baseline proposer is
switched off, and the selector committee and the conflict arbiter, whose only caller is the
baseline branch, never run. Every answer therefore comes from the market-of-claims path
(`trace.selected_source` is always `moca`). The paper marks this as MoCA*.

## Patches (against commit `f8004486749f`, both in `mocafin/llm_client.py`)

| patch | what it changes | why | restore upstream |
|---|---|---|---|
| `0001-omit-temperature.patch` | `temperature` is left out of the request. | The backbone serves only its default temperature and refuses any other value. `MOCAFIN_TEMPERATURE` cannot help, because call sites pass `0.0` explicitly. | `MOCAFIN_OMIT_TEMPERATURE=0` |
| `0002-reasoning-effort-medium.patch` | `reasoning_effort` is sent on every call of the vllm backend; unset or empty `MOCAFIN_REASONING_EFFORT` means `medium`. | Every agent of the comparison sends reasoning effort medium explicitly; upstream sends no effort field and offers no switch for one. | none: the field is always sent (`MOCAFIN_REASONING_EFFORT=low\|high` changes its value) |

Both benchmarks apply the same series to one clone, `$COMPARE_AGENTS_DIR/moca_agent`.

`0002` stacks on `0001` (its lines sit inside the context of `0001`), so the series cannot be
reverse-checked patch by patch. Verify a clone by rebuilding `mocafin/llm_client.py` from the pinned
commit plus the series and comparing bytes.

Upstream varies the temperature by call site (0.2 by default, 0.0 where it wants determinism).
None of that survives patch 0001: what runs is MoCA-Agent's pipeline on a backbone without a
temperature setting, the same constraint the coding agent runs under.

A second `chat.completions.create` exists in `mocafin/vision/transcriber.py`. It is not patched:
`--vision_transcribe` defaults to `off` and neither benchmark passes it. A run that turns vision on
needs the same two changes there.

`chat_template_kwargs` needs no patch: upstream ships `VLLM_DISABLE_CHAT_TEMPLATE_KWARGS=1`.

## Operating point

The commands of upstream `docs/datasets.md`, unchanged except for the number of workers:
`python -m mocafin.evaluate --dataset financemath --data_path data/raw/financemath/validation.json`
and `--dataset multihiertt` on the development split; `--eval_protocol default`; no
`--percent_normalize` (upstream does not use it on these datasets, and turning it on would change
MoCA's own verdicts). The MoCA-Agent paper evaluates FinanceMath on the 200-question validation
split and reports answer accuracy on MultiHiertt. `LLM_BACKEND=vllm` selects the OpenAI-compatible
client; `run.sh` maps `VLLM_BASE_URL`, `VLLM_API_KEY` and `VLLM_MODEL_NAME` to the endpoint, key and
`BACKBONE_MODEL` of the comparison.

## Data to prepare

`python -m compare sota setup moca_agent` clones the repository at the pinned commit, applies and
verifies the series and prints the commands that build the environment of the clone from
`requirements.lock` (`--create-env` runs them). Two data files then go under the clone:

- `data/raw/multihiertt/dev.json`: `python scripts/download_data.py --datasets multihiertt` in the
  clone (Hugging Face `yilunzhao/MultiHiertt`).
- `data/raw/financemath/validation.json`: upstream's download script reads the gated Hugging Face
  repository `yale-nlp/FinanceMath` and fails without access. The same split is the file
  `data/validation.json` of the benchmark's public GitHub repository `yale-nlp/FinanceMath`.

Row `i` of each file is instance `i` of the benchmark folder. `prepare_multihiertt.py` asserts this
by `uid` for every selected instance; `score.py` refuses a record whose gold answer differs from the
benchmark's.

## How the two benchmarks run

**financemath** runs on the host behind the egress proxy (model endpoint only), on the whole
validation file. `mocafin.evaluate` has no id selector, so `--ids` must list all rows or a prefix
(`check_ids_financemath.py`).

**multihiertt** runs inside the egress-control sidecar, because MoCA executes model-written Python
with the clone root as working directory and the development split with its answers lies there.
`run.sh`

1. writes a subset file with the selected rows, in the order of the id list, containing only
   `uid`, `paragraphs`, `tables`, `qa.question` and a sentinel in place of `qa.answer`, and checks
   with MoCA's own loader that question, table and context are identical to the full file;
2. starts the container with four mounts: `mocafin/` and the Python environment read-only, the
   interpreter the environment links to, and `<out>/sandbox_home` as the only writable folder. The
   clone's `data/` is never mounted, and the command refuses to start if it is visible;
3. restores the real answers afterwards (`rehydrate_multihiertt.py`) and recomputes MoCA's own
   verdict with the clone's `answers_match`.

The subset file inside the container carries the questions, tables and paragraphs of the other
selected items, never their answers.

The sidecar recipe needs the usage meter and the egress proxy to listen on `DOCKER_BRIDGE_IP`;
`run.sh` rewrites the loopback address in `OPENAI_BASE_URL` and the proxy variables to the bridge
address and puts that address into `NO_PROXY`.

Nothing is order-dependent: items are independent, and the number of workers changes only the
wall-clock time.

On both benchmarks every model call carries `reasoning_effort: medium` (patch 0002); `run.sh`
exports `MOCAFIN_REASONING_EFFORT=medium`.

## Settings

`run.sh` reads these variables; `python -m compare sota run ... --env NAME=VALUE` passes one.

| variable | default | meaning |
|---|---|---|
| `MOCA_WORKERS` | 4 on multihiertt, 8 on financemath (upstream's command uses 16) | worker threads of `mocafin.evaluate` |
| `COMPARE_SANDBOX` | `compare/metering/harbor_sandbox.sh` | the sidecar wrapper (multihiertt) |

Set by the user before a MultiHiertt run: `SIDECAR_IMAGE` (`compare/metering/README.md`). The
environment's interpreter must not be the system Python of the host: the folder it lives in
(`sys.base_prefix`) is mounted into the container at the same path. The materialized instances
are read from `$COMPARE_WORK/instances/<benchmark>/_cmp/variables/`, where
`python -m compare.harness.materialize <benchmark>` writes them.

## Scoring

`score.py` hands `agent_answer` to the benchmark's evaluator, the instrument the coding agent is
graded by. On FinanceMath this is the official matcher, which compares absolute values and accepts
an exact power-of-ten ratio; MoCA's own protocol is sign-sensitive and tolerates more rounding, so
the two disagree on some items (kept as `moca_is_correct`). On MultiHiertt the evaluator applies
MoCA's `answers_match`, and the paper's metric also accepts a prediction whose magnitude matches a
positive gold answer, which is the sign convention of the official MultiHiertt scorer; the rule
applies to both agents. `score.py` applies it on top of the evaluator's verdict (`correct` in the
output; `evaluator_correct` is the evaluator's own verdict), so the result is the same whether or
not the evaluator applies the rule itself.

## Checks that catch a silently wrong run

- **Code Execution Rate, not accuracy.** If every model call is refused, MoCA still prints an
  answer accuracy of 0.00%. A code execution rate of 0% and `[SKIP idx=N] BadRequestError` lines
  in the output are the sign of a refused parameter.
- **Accuracy printed inside the container** on MultiHiertt is 0.00% by construction (the gold is
  a sentinel). Use `moca_own_metrics.json` and `score.py`.
- **Effort on the wire.** `effort_guard.py` stubs the client's `create` call and asserts the
  arguments it would send: medium when unset, empty or blank; an explicit value survives; no
  temperature. `run.sh` runs it on the host, and on MultiHiertt again inside the container, before
  the first call. `effort_audit.py` then checks in the meter's log that every call carried `medium`.
- **`METER_STRIP_KEYS`** is cleared by the runner (the recipe declares no `meter_strip_keys`), so
  the meter forwards every request unchanged; `run.sh` also unsets it for its own processes.
- **`n_refused_gold_mismatch` and `n_missing`** in the score summary must be 0.
- **Official MultiHiertt EM and F1** need `numpy` and `scipy` in the scoring interpreter
  (`python -m compare sota score ... --python <interpreter>`). Without them those two columns are 0
  with `n_scorer_errors` equal to the number of instances; the `correct` column does not depend on
  them.
- **`NO_PROXY`** inside the sidecar must contain the bridge address; otherwise every model call is
  sent to the egress proxy and refused, and the meter records nothing.
