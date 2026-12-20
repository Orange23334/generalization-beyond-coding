# Extending the comparison

The comparison system has three plug-in points: a benchmark folder, a SOTA-agent recipe and a coding-agent
adapter. Each is a folder of its own; nothing else in the repository changes when one is added.

## A benchmark

A benchmark is a folder `benchmarks/<slug>/`. `compare/harness/README.md` ("What a benchmark folder provides")
describes its files and their interfaces:

| File | Content |
|---|---|
| `dataset_adapter.py` | loads the dataset at a pinned revision into `$COMPARE_WORK/datasets/<slug>/`; the row order defines the instance index |
| `generator.py` | `generate_instance(index, benchmark_root)`: the prompt variables, staged files, gold record and task signature of one instance |
| `evaluator.py` | `evaluate(workspace, answer, gold, instance_index=...)` for one answer and `aggregate(records)` for the headline metric |
| `run_policy.json` | `web_mode` and its source `web_mode_source`, `k`, `emit_n`, optional `tool_hosts`, `prompt_order`, `answer_format_note`, and the paired SOTA agent under `comparator_repo` (`system`, `url`, `commit`) |
| `generator_summary.json` | optional: packages the agent finds installed, verifier time limit and network |
| `paper_sample.json` | optional: the instance ids of a row and its `emit_options` |
| `README.md` | the data and its license, the metric, the web setting, the paired agent |

The two commands that turn it into Harbor tasks, and the free check of its network statements:

```bash
python -m compare materialize <slug> --n 3
python -m compare emit <slug>
python -m compare check web-policy --benchmark <slug>
```

Then `python -m compare run --tasks $COMPARE_WORK/tasks/<slug> --agent codex --only delivery,oracle,nop`
(Docker) checks that staged files arrive, that the oracle scores 1.0 and that an empty answer scores 0.0. The
statistics compute a benchmark that `results/benchmarks.csv` does not list with the unified method.

To find the comparable SOTA agent of a new benchmark, `monitor/audit/README.md` (section 6, "Adding one
benchmark") gives the commands of the audit.

## A SOTA agent

A purpose-built agent is a recipe `sota_agents/<id>/`. The contract is `sota_agents/README.md`; the commands
are in `compare/sota/README.md`. The minimum recipe is `recipe.yaml`, `README.md`, `NOTES.md`, a lock file,
`run.sh` and `score.py`:

```yaml
id: my_agent
name: "MyAgent"
benchmarks: [my_benchmark]
upstream:
  url: https://github.com/example/my-agent
  commit: 0123456789abcdef0123456789abcdef01234567      # also comparator_repo.commit of the benchmark's run_policy.json
  license: MIT
python: "3.12"
lock: requirements.lock
patches: []
patches_included: true
entry: {run: run.sh, score: score.py}
backbone:
  api: chat
  env: {OPENAI_BASE_URL: OPENAI_BASE_URL, OPENAI_API_KEY: OPENAI_API_KEY, MODEL: BACKBONE_MODEL}
  reasoning_effort: medium
  small_model_roles: []
services: []
secrets: [OPENAI_API_KEY]
network: {extra_allow: [], deny: []}
sandbox: host
order_dependent: false
operating_point: ["the configuration of the agent's published score"]
deviations: []
```

`run.sh` takes `--benchmark <slug> --ids <ids.json> --out <run folder>` and leaves one record per instance in the
run folder; `score.py` takes `--benchmark <slug> --run <run folder> --out <scores.jsonl>` and scores the records
with the benchmark's evaluator (section 7 of the contract gives the format). `sandbox: host` is only for an agent
that executes no model-written code; section 3 of the contract describes the sidecar modes. Check the recipe and
plan a run without starting anything:

```bash
python -m compare sota check my_agent
python -m compare sota run my_agent my_benchmark --dry-run --name first
```

## A coding agent

A coding agent is an adapter `compare/coding_agents/<agent>/adapter.py`, registered under its Harbor agent name
in `ADAPTERS` of `compare/coding_agents/__init__.py`. `compare/coding_agents/README.md` lists the members an
adapter defines (`NAME`, `KEY_ENV`, the default version, model and effort, `web_setting`, `policy_tool_hosts`,
`allowed_hosts`, `harbor_args`, `host_env`, `preflight`, `read_trial`, `classify`, `wrote`) and the steps for a
third agent ("Adding a third coding agent"): Harbor must have an installed-agent class for it, the web switch
must fail closed, and every model the agent can call by itself is pinned. `tests/harness/test_adapters.py` shows
how the flags of an adapter are tested.
