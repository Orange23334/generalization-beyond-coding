# Overview: the paper's method next to the code

The paper's method has four steps (Section 3 and Figure 1): identify the comparable state-of-the-art (SOTA)
purpose-built agent of a benchmark, run it and a coding agent on the same executable task, explain the
differences from the traces, and test the explanations with ablations. This document describes each step: what
the paper says, which programs carry it out, what they read and write, and which decisions a person makes. All
commands run from the repository root; locations come from `compare/paths.py` (Python) and `compare/env.sh`
(shell), and everything generated goes under `COMPARE_WORK` (default `./work`).

## Step 1: identify the comparable SOTA agent

**What the paper says** (Section 3.1, Appendix A). For a benchmark `b` with defining paper `p_b`, an LLM reads
the official metrics from `p_b`; the papers that cite `p_b` and name `b` are retrieved; from each paper an LLM
extracts results (method, metric label, score, deviations) with a verbatim quotation, and a second pass checks
that each score belongs to the method, the benchmark and the metric; each method is classified as a
purpose-built agent, a standalone model or a human baseline, and its code repository is located; each metric
label is mapped to an official metric. The resulting leaderboard is filtered to comparable records (a
purpose-built agent with public code, a replaceable backbone model, a documented subset), the highest-scoring
record per official metric is proposed, and an author selects the comparable SOTA agent.

**Programs.** `monitor/audit/run_audit.py` (also `python -m compare audit`) runs 42 entries in a fixed order.
Each entry belongs to one of six public stages; `python monitor/audit/run_audit.py --list` prints them with
their scripts.

| Stage | What it decides | Paper |
|---|---|---|
| `identity` | the defining paper, the benchmark's names and parent benchmark, scope, testability, the official metrics and their direction, the size of the task set | official metrics `M_b` |
| `collect` | which papers cite the defining paper and name the benchmark outside comments and related work | the paper set `P_b` |
| `extract` | per paper: method, score, metric label, deviations and backbone, each with a quotation; the mechanical gates on quotation, table cell, column, binding, direction and method name | the results `(a, m, s, δ)` |
| `verify` | per row, in a separate pass: does the number belong to this method, benchmark and metric; the method type | the second LLM pass and the classification |
| `code` | for agent rows: where the repository is and whether its contents implement the method | the code repository |
| `rank` | which labels name an official metric; the official leaderboard, kept apart from paper rows; the page payload and the page | the metric mapping and the leaderboard `L_b` |

**Reads and writes.** All data lives under one root, `AUDIT_ROOT` (default `$COMPARE_WORK/audit`). The input is
the benchmark catalog `_website_data.json` (a benchmark is added with `monitor/audit/add_benchmarks.py`). The
outputs are one record per benchmark (`_v3_audit/<benchmark>.json`), the page payload (`audit_data.json`), the
page (`site/index.html`) and, after review, the shortlist (`_candidate_set.json`). The stages call a model through
`OPENAI_BASE_URL` and fetch from Semantic Scholar, arXiv and GitHub; `monitor/audit/README.md` lists the
variables and estimates the cost before a run (`--estimate`). `python monitor/audit/render_leaderboard.py <name>`
prints one benchmark's board as text.

**The review page and the snapshot.** `monitor/web/build.py` inlines a data folder into one self-contained HTML
page, and `monitor/web/serve.py` serves it and stores the comments and stars that reviewers leave.
`monitor/data/` is the released snapshot of the audit records behind the paper; `python3 monitor/web/build.py`
builds the page from it without any network access.

**Decisions of a person.** The audit proposes; people decide. Reviewers read the boards on the page and mark
benchmarks and methods; `monitor/audit/candidate_set.py` turns the marks into a shortlist; every marked pair is
read back against the paper that prints its score; an author selects the comparable SOTA agent under the three
criteria and lists the higher published results that were not used. The selection is recorded in
`benchmarks/<slug>/run_policy.json` (`sota_system`, `sota_score`, `comparator_repo`), where the comparison
system reads it. Section 4 of `monitor/audit/README.md` lists the gates that must stay separate and the human
rulings that the code does not replace.

## Step 2: run both agents on the same task and compare

**What the paper says** (Section 3.2, Appendices C and D). The benchmark is implemented as a Harbor task that
gives an agent the instances and the data, tools and network access the benchmark provides to every entrant,
and scores the answers with the benchmark's scorer; a documented subset is evaluated on both sides. The released
code of the SOTA agent is set up with its own components, and missing artifacts are rebuilt with the release's
own code. Codex CLI and the SOTA agent run on the same backbone (`gpt-5.6-sol`, medium reasoning effort, one
attempt per instance); auxiliary steps that the release gives to a separate model run on `gpt-5.6-luna`.
All traces are collected, both agents are scored on the selected metric, and traces are scanned for leaked
answers.

The comparison system has three plug-in points. A **benchmark folder** defines the task, a **coding-agent
adapter** defines how a coding agent is run, and a **SOTA-agent recipe** defines how a purpose-built agent is
set up, run and scored. Everything else is shared.

### The benchmark folder

`benchmarks/<slug>/` holds `dataset_adapter.py` (downloads the dataset at a pinned revision into
`$COMPARE_WORK/datasets/<slug>/`; the row order defines the instance index), `generator.py` (writes one instance:
prompt variables, staged files, the gold record), `evaluator.py` (`evaluate()` for one answer, `aggregate()` for
the headline metric), `run_policy.json` (the run specification: web mode, attempts, the SOTA agent and its
pinned commit), `generator_summary.json` (packages, digests, the score of a solver that does no work) and
`paper_sample.json` (the instance ids of the paper's row and the options that build its setting). The same
evaluator scores both agents.

### The coding agent

| Step | Program | Reads | Writes |
|---|---|---|---|
| materialize | `python -m compare materialize` (`compare/harness/materialize.py`) | the benchmark folder, the dataset | `$COMPARE_WORK/instances/<slug>/` |
| emit | `python -m compare emit` (`compare/harness/emit_tasks.py`) | the instances, `run_policy.json`, the evaluator | one Harbor task per instance in `$COMPARE_WORK/tasks/<slug>/`: prompt, `task.toml`, image, verifier, oracle |
| check | `python -m compare check web-policy`, `delivery` | the tasks | a verdict per benchmark; `environment_record.json` |
| run | `python -m compare run` (`compare/harness/run_stages.py`) | the tasks, the adapter of the agent | a Harbor job in `$COMPARE_WORK/jobs/` |
| score | `python -m compare score` (`compare/harness/aggregate.py`) | the job, the evaluator copied into each task | the benchmark's headline metric, and a scan of open-web trials for the gold answer |

`run` executes ten named stages and records each: before the paid run, that the tasks match their recorded
digests (`manifest`), that staged files reach the container (`delivery`), that a correct answer scores 1.0
(`oracle`) and an empty one 0.0 (`nop`), and that the model endpoint is reachable from inside the egress sidecar
(`preflight`); after it, that the agent acted and the grader graded (`usable`), and the headline metric
(`aggregate`). These are the checks of Appendix C.1. The two remaining stages, `check` (before the run) and
`analyze` (after it), are reviews by Harbor's own model judge; they need `ANTHROPIC_API_KEY` and are skipped
without it. The adapter in `compare/coding_agents/<agent>/adapter.py`
supplies everything that depends on the agent: the version pin, the reasoning effort, the web switch derived
from the run policy, the allowed model host, the credential and how a trial is read and classified.

### The SOTA agent

| Step | Program | Reads | Writes |
|---|---|---|---|
| check | `python -m compare sota check` (`compare/sota/check.py`) | `sota_agents/<id>/` | a verdict per recipe; starts nothing |
| setup | `python -m compare sota setup` (`compare/sota/setup.py`) | `recipe.yaml`, the patch series | the clone at the pinned commit with the patches applied and verified, in `$COMPARE_AGENTS_DIR/<id>` |
| probe, run | `python -m compare sota probe`, `run` (`compare/sota/run.py`) | the recipe, `paper_sample.json` or another ids file | a run folder `$COMPARE_WORK/runs/<benchmark>/<name>/` with the agent's records, `usage.jsonl` (every model call), `egress.jsonl` (every connection attempt) |
| score | `python -m compare sota score` (`compare/sota/score.py`) | the run folder, the benchmark's evaluator | `scores.jsonl`, one line per instance |

Every run goes through `compare/metering/probe.sh`, which puts a usage meter in front of the model endpoint and
an egress proxy in front of everything else, so that the purpose-built agent runs under the same network rule as
the coding agent and every call it makes is recorded. Recipes whose code executes model-written code run inside
a container that shares the network of Harbor's egress sidecar. `compare/metering/gates.py` holds the checks
after a run (same questions, the expected model only, the agent's own stages ran, the network log against the
policy); `compare/metering/cost_gate.py` projects the cost of a full run from a one-instance probe.
`compare/services/embedding/` serves the open-weight embedding models that three agents retrieve with.

### Leak scans

On benchmarks that permit web access, the paper scans every trace for leaked answers; a leaking instance is
removed from both agents or run with the leaking sites blocked (Appendix I.2). `python -m compare score` scans open-web trials for the gold answer's wording
and for requests to a place that publishes the answer key; `compare/harness/audit_web_search.py` reports the
provider-side web searches of a job; `compare/harness/tools/leakcheck_gisa.py` checks GISA trials against GISA's
public answer files. `compare/harness/tools/route_through_proxy.py` puts the tasks of such a run behind the
deny-list proxy with the hosts of `compare/harness/tools/deny_hosts.txt`; for a purpose-built agent,
`PROBE_EXTRA_DENY` and `PROBE_DENY_HUGGINGFACE=1` give its proxy the same hosts (`compare/metering/README.md`,
"Blocking hosts"). Whether an instance is removed is a
decision of a person; the removals of the paper are recorded in the `removed` field of `paper_sample.json`.

### Decisions of a person in step 2

The subset and the instance ids of each row (`paper_sample.json`; every draw was fixed before the purpose-built
agent ran, Appendix I.1); the web mode of each benchmark (`run_policy.json`, with its source in
`web_mode_source`); each patch to a purpose-built agent and its reason (`NOTES.md` of the recipe); the settings
written for an older backbone that are adjusted or dropped (`deviations` in `recipe.yaml`); and the removal of
leaking instances.

### The statistics and the verdict

`compare/stats/` turns per-instance records of both agents into one row per benchmark
(`python -m compare stats`), the results table (`report`) and the cost tables (`cost`). The input has one row per
benchmark, agent and instance (`results/README.md` describes the columns); `results/benchmarks.csv`
gives each benchmark's metric type, resampling cluster, statistical method and cost rule. For each benchmark the
row holds both mean scores on a 0 to 100 scale, the paired difference (coding agent minus purpose-built agent),
its 95% interval from a paired bootstrap with 20,000 resamples over clusters of instances that share a source,
and a two-sided p-value: the exact McNemar test for right-or-wrong scores, a paired sign-flip test for graded
scores. An agent is significantly better when `p < .05` and the difference has its sign; otherwise there is no
significant difference. `results/README.md` lists the method of every benchmark and the `--unified` option,
which applies one method to all.

## Step 3: explain the differences from the traces

**What the paper says** (Section 3.3, Appendices E and I). LLM agents (Claude Code with Claude Opus 5.5) serve as
annotators under written guidelines, and a human confirms every label. For each requirement of an instance they
check whether each agent saw it, used it and carried it into its answer; for each instance that only one agent
answers correctly they label the main reason for the win; for each failure they label the earliest cause in five
groups (retrieval failure, processing loss, reasoning error, early termination, format error), with failures of
the benchmark labelled apart.

**Programs.** `explain/codebook.md` defines the failure codes and their order of decision;
`explain/win_reasons.md` the reasons for one-sided wins; `explain/briefs/rater.md` and
`explain/briefs/adjudicator.md` are the instructions to the two raters and the adjudicator.
`python -m explain.aggregate` turns the label tables into the shares, rates and intervals of the paper, and
`python -m explain.figures` draws the failure figures; `explain/README.md` gives the schema of the label tables
they read. The repository holds no program that launches annotators.

**Decisions of a person.** Confirming every label, and ruling on the labels that mark a failure of the benchmark
(a wrong reference answer, a scorer that rejects an equivalent answer).

## Step 4: test the explanations

**What the paper says** (Section 4, Appendix I). Ablations give Codex the purpose-built agent's data or tools, or
instruct it to follow the agent's steps, and compare again on the instances concerned.

**Programs.** An ablation is a run of the same comparison system on a changed task, so it needs no program of
its own. The emitter and the run accept a corpus mounted read-only (`emit --corpus-mount`, `run --mount-ro`) and
additional reachable hosts (`run --extra-allow-host`), and a benchmark's generator can carry a prompt variant
(for InsightBench, `INSIGHTBENCH_PROMPT`). The records of an ablation go through the same statistics. Which
explanation an ablation tests, and on which instances, is a decision of a person.

## Where to go next

- `docs/reproduce.md`: the paper's settings, rebuilding the tasks of a row, running each side, computing the table
  from your own records, the scoring rules, and what a new run cannot reproduce exactly.
- `docs/extending.md`: add a benchmark, a SOTA agent or a coding agent.
