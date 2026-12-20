# Reproducing a row of the results table

This document covers the settings of the paper that the code applies by default, how to rebuild the tasks of a
row, how to run each side, how to compute the table from your own records, the scoring rules that the paper
states, and what a new run cannot reproduce exactly. All commands run from the repository root with Python 3.10
or newer (`python -m` puts the root on the import path).

## (a) The settings of the paper

The defaults of the code are the settings that the paper states (Section 3.2 and Appendices C and D).

- **Backbone.** Both agents call `BACKBONE_MODEL` (default `gpt-5.6-sol`) through `OPENAI_BASE_URL`. Auxiliary
  steps that an agent's release gives to a separate model run on `SMALL_MODEL` (default `gpt-5.6-luna`); each
  recipe's `recipe.yaml` names them under `small_model_roles`.
- **Reasoning effort.** Every agent sends reasoning effort `medium` explicitly: the coding-agent adapters by
  default, and every recipe through the agent's own configuration or a patch that adds the setting.
- **One attempt per instance.** A trial lost to infrastructure before the agent delivered an answer is not an
  attempt (`compare/harness/README.md`, item 15); everything else, refusals included, is the agent's result.
- **Sampling.** No temperature, top-p or seed is set on the coding agent. The paper's endpoint accepts only its
  default temperature of 1.0, so a recipe whose release requests another value runs with the endpoint's default.
- **Environment and network.** The coding agent gets the data, tools and network access that the benchmark
  provides (`run_policy.json`, `web_mode`). A purpose-built agent's code runs under the same environment and
  network restrictions; an agent that runs on the host does so behind a proxy that admits only the model
  endpoint (`compare/metering/README.md`). On a benchmark with web access both agents have the open network
  and nothing is refused; the options that block hosts for a run with leaking sites blocked are described in
  `compare/metering/README.md`, "Blocking hosts".
- **Instances.** `benchmarks/<slug>/paper_sample.json` lists the instance ids of the row; both agents run on
  them.

## (b) Rebuilding the tasks of one row

Under `emit_options`, `paper_sample.json` lists what produces the row's setting. Each entry names its step:
`materialize: NAME=value` (an environment variable at materialize time), `emit_tasks: <options>` (options of the
emit command), `tool: <command>` (a builder to run after the emission) and `run_stages: <options>` (options of
the run). `emit_note`, when present, names what has to be in place first. For a row with the options
`["emit_tasks: --prompt-form v1"]`:

```bash
python -m compare materialize scitab --ids benchmarks/scitab/paper_sample.json
python -m compare emit scitab --prompt-form v1
```

`materialize` downloads the dataset at the adapter's pinned revision on first use; an instance id is a position
in the adapter's row order (GISA: `materialize --ids` reads the `instance_index` list of the file).

| Benchmark | `emit_options` |
|---|---|
| Test of Time, ELAIPBench, IndustryOR, MultiHiertt, SciTab, FinanceMath, BRIGHT, MedAgentsBench, EarthBench | `--prompt-form v1` |
| SSTQA (zh), MortarBench, STaRK-PrimeKG, FrontierScience, ChemBench, MatSciBench, GISA, OOLONG | none (SSTQA, MortarBench and MatSciBench need the files that their `emit_note` names) |
| InsightBench | `INSIGHTBENCH_PROMPT=official` (the default) |
| Biomni-Eval1 | `BIOMNI_EVAL1_LABBENCH_FORMAT=letter_only`, `--prompt-form v1`, `tools/make_datalake_tasks.py` and run options: the official setting, with the E1 data lake mounted read-only and open web access (README, "Web access and resources") |
| CRAG (KG) | `tools/make_mockapi_tasks.py` and run options: the coding agent queries the benchmark's official mock knowledge-graph API itself, as CacheRAG does (README, "Building the paper's row") |

## (c) Running each side

The commands need a model endpoint and Docker, the coding agent also the patched Harbor
(`compare/third_party/harbor/README.md`), and they cost money. Copy `.env.example` to `.env`, set at least
`OPENAI_BASE_URL` and `OPENAI_API_KEY`, and load it with `set -a; . ./.env; set +a`. The example is IndustryOR,
whose scorer is deterministic.

**The coding agent.**

```bash
python -m compare materialize industryor --ids benchmarks/industryor/paper_sample.json
python -m compare emit industryor --prompt-form v1
python -m compare check web-policy --benchmark industryor
python -m compare run --tasks $COMPARE_WORK/tasks/industryor --agent codex --only manifest,delivery,oracle,nop,preflight
python -m compare run --tasks $COMPARE_WORK/tasks/industryor --agent codex
python -m compare score $COMPARE_WORK/jobs/<job>
```

`run` installs Codex CLI 0.149.1 in each container and runs it on `openai/$BACKBONE_MODEL`; the web switch follows
the benchmark's `web_mode`. For an endpoint other than api.openai.com add `--ak config=<provider file>`
(`compare/coding_agents/codex/provider.example.toml`). A benchmark scored by a judge model needs the judge's
endpoint in the verifier: pass it with `--ve OPENAI_BASE_URL=... --ve OPENAI_API_KEY=...`. `compare/harness/README.md`
describes every stage and option, and `compare/coding_agents/README.md` the second configuration of the paper
(Claude Code on Claude Opus 5.5).

**The SOTA agent.**

```bash
python -m compare sota check reloop
python -m compare sota setup reloop --create-env
python -m compare sota run   reloop industryor --dry-run --name full
python -m compare sota probe reloop industryor --name probe1
python -m compare sota run   reloop industryor --name full
python -m compare sota score reloop industryor --run full
```

`run` reads the ids of `benchmarks/industryor/paper_sample.json` and writes `$COMPARE_WORK/runs/industryor/full/`;
`score` writes `scores.jsonl` there. `compare/sota/README.md` walks through this example, and each recipe's
`NOTES.md` lists the data, services and settings its agent needs.

## (d) Computing the table from your own records

The statistics read one CSV file with one row per benchmark, agent and instance; `results/README.md` describes
its columns (`benchmark`, `agent`, `instance`, `seq`, `score`; `cluster`, `stratum` and `cost_usd` where they
apply). The coding agent's score of an instance is the reward of its trial (the task folder `<slug>-<index>`
names the instance); the purpose-built agent's score is the `score` of the instance's line in `scores.jsonl`.
For CRAG the column holds the signed truthfulness value (-1, 0, +1) that the evaluator records beside the
reward. The repository has no program that joins the two sides into this file. With it:

```bash
mkdir -p work
python -m compare stats  --records <records.csv> --out work/rows.csv
python -m compare report --rows work/rows.csv --format md     # or --format tex
python -m compare cost   --records <records.csv> --format md
```

`stats` uses the per-benchmark method of `results/benchmarks.csv`; a benchmark that the file does not list, or
every benchmark with `--unified`, is computed with one common method. `results/rows.csv` is the paper's table in
the format that `stats` writes.

## (e) Scoring rules that the paper states

The evaluator of each benchmark implements its metric and scores both agents; the run policy and the README of
the benchmark name the judge where there is one.

| Row | Rule | Where it is implemented |
|---|---|---|
| every row | An answer is read from the answer file, or else from the agent's final message | `python -m compare score` for the coding agents (it prints how many answers came from the final message); `compare/metering/extract_answers.py` and the recipes' `score.py` for the purpose-built agents |
| every row | A grader that cannot run yields no measurement, not a wrong answer | `tests/check.py` of every emitted task exits with an error, and the scorer's record in `detail.json` shows that it did not grade (Harbor's reward file still reads 0); `python -m compare score` reports trials without a scorer record |
| MultiHiertt | MoCA-Agent's answer accuracy (a number within 1%, or the same value as a percentage or a fraction); a prediction whose absolute value matches a positive reference also counts as correct | `benchmarks/multihiertt/evaluator.py` |
| GISA | Each question is scored with the official metric of its answer type | `benchmarks/gisa/evaluator.py` (`per_type_score`); `sota_agents/searchos/score.py` uses the same map |
| CRAG (KG) | `claude-sonnet-4.5` judges every answer | `benchmarks/crag/evaluator.py` |
| SSTQA (zh) | `gpt-5` judges both agents with ASTRA's released judge prompt | `benchmarks/sstqa_zh/evaluator.py` (the default; it needs the judge file that the repository does not include) |
| FrontierScience | A GPT-5 rubric judge at high reasoning effort; an answer passes at 7 of 10 or more | `benchmarks/frontierscience_research/evaluator.py` |
| InsightBench | G-Eval with `gpt-4o` | `benchmarks/insightbench/evaluator.py` |
| IndustryOR | Relative tolerance 1e-6 against the original answer key | `benchmarks/industryor/evaluator.py` |
| EarthBench | Only the tasks on which the benchmark's two released answer keys agree are compared | `paper_sample.json` (`removed`) |
| MatSciBench, Biomni-Eval1, FrontierScience | An instance whose trace reached a leaked answer is removed from both agents, or replaced by a seeded draw | the scans of `python -m compare score`, `compare/harness/audit_web_search.py` and `compare/harness/tools/leakcheck_gisa.py`; the removals and the replacement are in `paper_sample.json` (`removed`, `replaced`) |
| every row | The cost ratio is taken on the instances both agents answer correctly (GISA and InsightBench: all paired instances); every recorded call is priced at list rates, cached input at 10% of the input rate | `compare/stats/cost.py` with the `cost_rule` column of `results/benchmarks.csv`; `compare/metering/prices.example.json` is an example price file of the meter |
| MultiHiertt, FinanceMath | The cost ratio is a ratio of whole-run totals, because MoCA-Agent's cost is metered per run | from the totals of the two runs; `python -m compare cost` gives the per-instance ratio |

## (f) What a new run cannot reproduce exactly

- **Model endpoints.** The endpoint decides what a request may contain and how it samples: another endpoint may
  accept parameters that the paper's endpoint refuses, or refuse ones it accepts. Without a fixed seed, repeated
  runs give different answers. `BACKBONE_MODEL` and `SMALL_MODEL` must be the names under which the endpoint
  serves `gpt-5.6-sol` and `gpt-5.6-luna`; another model is another experiment. Judges are reached the same way.
- **Upstream sources that are not pinned.** The dataset adapters pin a revision where the source allows it, but
  some read a moving branch or a class that downloads the data itself (the READMEs of ELAIPBench, FinanceMath and
  Biomni-Eval1 say so). The pip layer of every task image is resolved when the image is built, and
  `python -m compare check delivery` records what was installed. S1-NexusAgent's sandbox image is the `latest`
  tag of its upstream image.
- **The Harbor version.** The two patches apply to Harbor 0.20.0 at commit `66af0501`; another Harbor version can
  build images, deliver prompts and enforce the network differently.
- **Search results.** On the benchmarks that permit web access (ChemBench, FrontierScience, GISA, InsightBench,
  MatSciBench, Biomni-Eval1), searches return what the web holds at the time of the run, and the search services'
  backends change. The same applies to the web searches of the audit.
- **Order-dependent agents.** CacheRAG carries a cache from one question to the next, so an answer depends on the
  questions before it. Its recipe accepts only the whole set in file order (`order_dependent` and
  `instance_selection` in `recipe.yaml`, section 6 of `sota_agents/README.md`).
- **The audit.** The judgments of the audit are those of the models at the time of the run, and its caches are
  not distributed; `monitor/audit/README.md`, section 7, lists what a fresh run changes.

## (g) Offline tests

```bash
tests/run_offline.sh              # every module: one line each, then a total
tests/run_offline.sh -v           # with the output of each module
tests/run_offline.sh stats        # only the modules whose path contains "stats"
```

They need no network, no model and no Docker; the runner removes the variables of `.env.example` from the
environment and points the proxy variables at a closed port. They cover the command line (`tests/test_cli.py`);
the coding-agent adapters and the rendered `harbor run` command (`tests/harness/test_adapters.py`,
`test_run_stages.py`); scoring, score merging, the usability checks and the web-search audit on synthetic jobs
(`tests/harness/test_scoring.py`); the pinned digests of the scorer files (`tests/benchmarks/test_scorer_digests.py`);
the meter, the egress proxy and the alignment check (`tests/metering/`); the 17 recipes against their schema, the
patch-series check, dry runs of every sandbox mode and one toy recipe end to end (`tests/sota/test_sota.py`); the
statistical tests, the verdict rule and the released table (`tests/stats/`); the monitor page
(`monitor/web/tests/test_web.py`); and the gates of the audit (`monitor/audit/test_audit_gates.py`, run when
`litellm` is installed).
