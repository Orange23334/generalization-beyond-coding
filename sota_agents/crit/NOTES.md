# CRIT on MortarBench: notes

## What the agent is

CRIT (Confidence Reflection Inference for Transactions) is the method introduced by the MortarBench
paper (arXiv:2606.19416) together with the benchmark. It is a confidence filter on top of the
benchmark authors' baseline agent. Per question the baseline makes one answering call and one
answer-cleaning call. On transaction-list questions CRIT asks the model to list every plausibly
related transaction with a confidence rating from 1 to 5 and keeps only those rated at least the
threshold T; the paper chooses T = 5. Other answer types run the baseline unchanged. There is no
retrieval and no tool on this path.

In the released code (https://github.com/mtoles/MortarBench, commit
`4e6c9a227f296dd5c1505f424789cd35bbe98058`) CRIT is the class `ThresholdAgent` in `agents.py`, reached
by `eval.py --model_type threshold --confidence_threshold 5`. It is not `ReflectionAgent`, which is a
different class with retrieval and a Python tool and appears in no table of the agent's paper.

## Patches

The three patches are applied in this order. They are not included in the repository (see README.md).

| patch | file | what it changes | why | switch back |
|---|---|---|---|---|
| `0001-gateway-model-name.patch` | `llm.py` | Adds `_gateway_alias()` and widens one test so that a model name with a provider prefix selects the OpenAI chat-completions branch. The prefix is read from `MORTARBENCH_GATEWAY_PREFIX`; dots are normalised to dashes; an id containing `/` is left to upstream's own branch. | `llm.py` dispatches on the prefix of the model id (`gpt-`, `claude-`, `gemini-`, or an id with `/`) and raises `Invalid model ID` for anything else before any request is made. An endpoint that serves the backbone as `<provider>-gpt-...` cannot be reached by flag or variable. The endpoint address needs no patch: `llm.py` passes no `base_url`, so the OpenAI SDK reads `OPENAI_BASE_URL`. | `MORTARBENCH_GATEWAY_MODELS=0` restores upstream's dispatch exactly. With a model id that starts with `gpt-` the patch changes nothing. |
| `0002-reasoning-effort-explicit-fail-closed.patch` | `llm.py` | Sends `reasoning_effort` on every chat-completions call of the `gpt-` branch, from `MORTARBENCH_REASONING_EFFORT` (unset or empty means `medium`; any value other than low, medium, high raises). Raises if function tools are passed together with an effort. | The comparison fixes the effort of both agents at medium and requires it to be visible in the usage log; upstream sends none. | There is no switch: remove the patch to send no effort. |
| `0003-save-finished-rows-on-abort.patch` | `eval.py` | When a run aborts (rate limit or other error), the rows that finished are saved and `MISSING_ROW_INDEXES.txt` names the rows still missing. | Upstream discards every finished row of an aborted run. | None needed; a run that does not abort is unaffected. |

The request the patched branch sends is `create(model=<model id>, messages=[...], seed=2,
reasoning_effort="medium")`: no temperature, no token limit, no tools.

## Operating point

- `--model_type threshold --confidence_threshold 5`: the agent's paper (Section 5, "We choose T=5")
  and the README's reproduce command.
- `--seed 2`: the README's reproduce command. The seed is sent to the endpoint and is part of
  upstream's cache key.
- `--trials 1`. The agent's paper reports the mean over three trials (Table 2 caption); the
  comparison runs every agent once per instance.
- Retrieval (`--use_rag`), tags (`--include_tags`) and the domain-expertise prompt stay off, as in
  the README's command.
- `baseline` (upstream's baseline agent, `MB_ARM=baseline`) is available for reference. On boolean
  and account questions the two agents send identical prompts.

## Data and environment to prepare

- No service, no GPU, no search. The run needs only the backbone endpoint.
- The instance set is the released 90 (the files `data/benchmark_dataset_metadata.json` and
  `data/benchmark_dataset_test_cases.jsonl` of the upstream repository). `eval.py` cannot read them
  directly; `mortarbench_load_released.py` stages them into `generated_data/released90/` of the
  clone, each statement wrapped as `{"plaid_files": [payload]}`. Its docstring explains why the
  wrapping is required. `run.sh` stages the set when it is missing.
- Environment: Python 3.12 from `requirements.lock`. Upstream's `requirements.txt` alone is not
  enough: it names `google-generativeai` while `llm.py` imports `from google import genai` (package
  `google-genai`), and `rag_pipeline.py` imports a class that LangChain 1.x no longer exports, so the
  lock pins `langchain<1.0`, `langchain-community<0.4`, `langchain-experimental<0.4` and
  `langchain-huggingface<0.3`.
- `GEMINI_API_KEY` must be set to any value: `llm.py` builds a Gemini client at import time. `run.sh`
  sets a dummy.

## Settings

`run.sh` is a host process, so it reads these from the environment in which the run is started
(`run --env NAME=VALUE` sets one for a single run):

- `BACKBONE_MODEL`: the name under which the endpoint serves the backbone (`MB_MODEL` overrides it
  for this recipe). `MORTARBENCH_GATEWAY_PREFIX`: see check 8 below.
- `MB_ARM` (`threshold`, the default, is CRIT; `baseline` is upstream's baseline agent), `MB_SEED`
  (default 2), `MB_DATASET` (default `released90`), `MB_QUESTION_COL` (default
  `rephrased_question`), `MORTARBENCH_REASONING_EFFORT` (default `medium`).
- `GEMINI_API_KEY` is set to a dummy value when it is absent; nothing on this path calls that
  provider.

## Order dependence

None. Instances are independent; `eval.py` runs up to ten at once for a model id without `/`
(there is no concurrency flag; the width is the smaller of ten and the number of ids). A stopped run
cannot be resumed: `eval.py` writes one results file into a fresh timestamped folder at the end.
With patch 0003, complete an aborted run by running the row indexes in `MISSING_ROW_INDEXES.txt`
as a second run.

## Checks against silently wrong runs

1. The document reaches the model. A statement staged verbatim is deleted by upstream's loader and
   the run still prints a score above the constant-answer floor. `check_manifest.py` and
   `check_document.py` run before any model call; do not replace them by `--include_tags`.
2. The cache is bypassed. Without `DISABLE_LLM_CACHE=1` a repeated run is answered from disk, and
   the CRIT run replays the baseline run's answers on boolean and account questions. The usage log
   must show two calls per instance (180 for the full set).
3. No `.env` file in the clone. `llm.py` loads it with `override=True`, which would replace the
   endpoint and the key after the system exported them, so calls would bypass the meter.
4. Every call carries `reasoning_effort: medium` and `seed: 2` in the usage log, on the
   chat-completions path.
5. The join is positional. `eval.py` numbers its records by dataframe row, not by the released
   question id; `score.py` asserts for every row that the record's number and gold answer are the
   ones of the id it scores.
6. The reported score is the benchmark evaluator's exact match over all 90 rows. `eval.py` prints
   an F1 and an exact-match figure of its own; they are kept in `scores.aggregate.json` as
   `upstream_reported` and are not the reported numbers.
7. `METER_STRIP_KEYS` is not set where the run is started. The usage meter would remove the listed
   request keys before it forwards a call, while its log shows the request as the agent sent it;
   `run.sh` refuses a run that has it.
8. Model name. With a model id that the endpoint serves under a provider prefix, set
   `MORTARBENCH_GATEWAY_PREFIX` to that prefix (including the trailing dash); otherwise `llm.py`
   raises `Invalid model ID` before the first call.
