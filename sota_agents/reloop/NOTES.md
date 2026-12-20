# ReLoop: deployment notes

## The agent

ReLoop (https://github.com/junbolian/ReLoop, ReLoop Research and Education License 1.0) is a fixed
pipeline for optimization modeling: one model extracts the problem's parameters, writes Gurobi code
through a four-stage chain, and the code is executed and checked at two levels (L1: execution; L2:
behavioral tests on constraints and objective terms), with regeneration and targeted repair. The
entry point is `run_ablation.py`; the backbone is the flag `-m`, the endpoint `--base-url` and
`--api-key`. It needs no GPU and no service; the solver is the Python package `gurobipy`, and the
runs of the paper used the size-limited license that ships with it.

## Patch (against commit `176a79072312`, file `run_ablation.py`)

| patch | what it changes | why | restore upstream |
|---|---|---|---|
| `0001-treat-gpt5-as-a-reasoning-model-and-pin-the-effort.patch` | Adds the name prefixes `gpt-5` and `gpt-6` to ReLoop's reasoning-model test, sends `reasoning_effort` (from `RELOOP_REASONING_EFFORT`, default `medium`) on that branch, and adds "without reasoning_effort" to the retry ladder that already drops `seed` and `temperature` when an endpoint refuses them. | `REASONING_MODELS` is a fixed set that predates the GPT-5 family, so upstream sends a gpt-5 backbone down the non-reasoning branch: `max_tokens`, `temperature=0`, and no reasoning effort, i.e. whatever the endpoint defaults to. Both agents of the comparison run at medium effort. | revert the patch; `RELOOP_REASONING_EFFORT` sets any other effort |

What this costs the comparison: ReLoop's configuration for a non-reasoning backbone is
`temperature=0`; that is not what runs. What runs is ReLoop's pipeline on a reasoning backbone at
the effort the coding agent uses.

The model name must start with `gpt-5` or `gpt-6`. If the endpoint needs another spelling of the
backbone (a provider prefix, for example), add that prefix to `REASONING_PREFIXES` in the patched
file; `run.sh` refuses other names, because the run would otherwise silently take the
non-reasoning branch. With the default `BACKBONE_MODEL` the patch takes the reasoning-model branch
and sends `max_completion_tokens` and `reasoning_effort: medium`, without a temperature.

## Operating point

`run_ablation.py -d data/IndustryOR_fixedV2.jsonl -m <backbone> --enable-cpt --workers 3 -v`: the
"CoT + ReLoop" column of the ReLoop paper (chain-of-thought generation, L1 and L2 verification). The
score is the share of problems whose final objective passes ReLoop's `pass_check` at relative
tolerance 1e-6, the value ReLoop's paper states for IndustryOR.

## Data

`data/IndustryOR_fixedV2.jsonl` comes with the clone: 100 problems with the answer key that
ReLoop's published score was measured on. The current release of the original dataset
(Hugging Face `CardinalOperations/IndustryOR`) has since changed ten of the answers; the benchmark
folder pins the former and `score.py` reports accuracy against the latter beside it
(`accuracy_vs_current_release`).

Two properties of the file matter:

- It is not strict JSONL: two lines end with a trailing comma. A parser that does not strip it
  drops 2 of the 100 problems without an error (`select_problems.py` and ReLoop's loader strip it).
- Its `id` starts at 1 while benchmark instances start at 0. `select_problems.py` matches by the
  instance's `problem_id` and checks the match by gold value.

`run_ablation.py` picks its tolerance from the NAME of the dataset file: a name containing
`IndustryOR` gives 1e-6, any other name falls back to 1e-4 / 1e-2. The subset file therefore keeps
the name `IndustryOR_fixedV2.jsonl`.

## Settings

`run.sh` reads `RELOOP_WORKERS` (default 3, the paper's setting; ReLoop's own default is 20; `python -m compare sota run ...
--env RELOOP_WORKERS=<n>` passes it). `setup` prints the commands that build the environment;
after them install ReLoop itself from the clone (`pip install -e <clone>`, see
`requirements.lock`). The materialized instances are read from
`$COMPARE_WORK/instances/industryor/_cmp/variables/`, where
`python -m compare.harness.materialize industryor` writes them.

## Sandbox and order

The run takes place on the host, behind the egress proxy that admits only the model endpoint.
ReLoop executes model-written solver code, and the dataset file with the answers lies in the clone;
read the model outputs for leaked answers when you use a run (`out/chat_logs.jsonl`). Problems are
independent; nothing is order-dependent.

## Checks that catch a silently wrong run

- **Score with `score.py`, not with ReLoop's summary line.** For a file not named for IndustryOR
  the summary prints accuracy at 1e-4 and 1e-2, and at 1e-2 a plainly wrong objective passes (a
  relative error of 0.03% is accepted).
- **`n_missing` and `n_refused_gold_mismatch`** in the score summary must be 0. A count of 98
  instead of 100 rows in `ablation_report.csv` is the trailing-comma problem.
- **Effort on the wire.** The retry ladder resends a refused request WITHOUT `reasoning_effort`,
  so an endpoint that refuses the field does not stop the run. Check in the meter's log
  (`usage.jsonl`, `req_params.reasoning_effort`) that the calls carried `medium`, and that no
  request carried `temperature`.
- **`[ablation] Cross-benchmark dataset detected -> eps=1e-6`** must be the first line of the
  output; `RetailOpt dataset` means the file name lost `IndustryOR`.
- **The endpoint path.** `run_ablation.py` appends `/v1` to a base URL that does not end in it and
  prints the result (`[ablation] endpoints=...`). For an endpoint whose path already ends in `/v1`
  nothing changes; for any other path the requests go to `<path>/v1/chat/completions`, which the
  endpoint must serve.
- **`n_final_equals_cot`**: on most problems the verification layers leave the first objective
  unchanged. That is the method's behavior on this benchmark, not a sign that the layers did not
  run; `Exec%` in the summary and the `l1_obj` / `l2_obj` columns show that they ran.
- **No objective.** A problem whose generated code never runs ends with an empty `final_obj` and is
  scored as wrong.
