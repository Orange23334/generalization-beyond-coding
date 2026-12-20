# compare/harness: from a benchmark folder to scored coding-agent runs

This folder turns a benchmark definition into Harbor tasks, runs a coding agent on them in an
isolated container, and scores the result with the benchmark's own scorer. The purpose-built
(SOTA) agents are run on the same instances and scored by the same scorer through `compare/sota`.

The folder has two halves. This document covers the first one in full (building the tasks) and
closes with the list of things that change results in either half.

| step | file | what it does | needs |
|---|---|---|---|
| 1 materialize | `materialize.py` | calls the benchmark's generator and writes each instance to disk | the dataset (downloaded on first use) |
| 2 emit | `emit_tasks.py` | writes one Harbor task folder per instance | nothing (no model, no network) |
| 3 check | `check_web_policy.py` | checks that the four statements about the network agree | nothing |
| 3 check | `check_delivery.py` | builds one image per benchmark and checks that staged files and prompt variables arrive | Docker |
| 3 check | `preflight_allowlist.sh` | checks that the model endpoint is reachable from inside Harbor's egress sidecar | Docker |
| run | `run_stages.py` | the staged driver around `harbor run`; `check_delivery.py` and `preflight_allowlist.sh` are its `delivery` and `preflight` stages | Harbor, Docker, model key |
| score | `aggregate.py`, `usability.py`, `audit_web_search.py`, `rerun/`, `rescore/`, `tools/` | headline metric, run-quality checks, trials lost to infrastructure and the trial that counts | see each file's `--help` |

Locations come from `compare/paths.py`. Everything generated goes below the work root
`COMPARE_WORK` (default `./work`); `.env.example` at the top of the repository lists the
variables. Harbor is used with the two patches in `compare/third_party/harbor`.

    python -m compare.harness.materialize scitab --n 20
    python -m compare.harness.emit_tasks scitab --n 20
    python -m compare.harness.check_web_policy --benchmark scitab
    python -m compare.harness.check_delivery $COMPARE_WORK/tasks/scitab
    OPENAI_BASE_URL=https://your-endpoint.example.com/v1 compare/harness/preflight_allowlist.sh

## What a benchmark folder provides

`benchmarks/<slug>/` holds everything that defines a benchmark:

| file | read by | content |
|---|---|---|
| `generator.py` | `materialize.py` | `generate_instance(index, benchmark_root)`: writes one instance (below) |
| `dataset_adapter.py` | the generator | loads the pinned dataset into `$COMPARE_WORK/datasets/<slug>/`; row order defines the instance index |
| `evaluator.py` and the modules it imports (`_official_*.py`) | `emit_tasks.py` (copied into every task), `aggregate.py` | `evaluate(workspace, answer, gold, instance_index=...)` for one instance and `aggregate(records)` for the headline metric |
| `run_policy.json` | `emit_tasks.py`, `check_web_policy.py`, `run_stages.py` | `web_mode` (`none`, `corpus_retrieval`, `open_web`), `web_mode_source`, `emit_n`, optional `prompt_order`, `answer_format_note`, `tool_hosts`, `k` |
| `generator_summary.json` | `emit_tasks.py`, `aggregate.py` | optional `environment_pip`, `environment_apt` (packages the agent finds installed), `verifier_timeout_sec`, `verifier_needs_network` |

## Step 1: materialize

    python -m compare.harness.materialize <slug> (--ids FILE | --n N | --all) [--force]

| option | meaning |
|---|---|
| `<slug>` | folder name under `benchmarks/` |
| `--ids FILE` | the instance indices to materialize: a JSON list of integers, a JSON object (its `instance_index` list when it has one, otherwise its `ids` list), or plain text with one index per line (`#` starts a comment) |
| `--n N` | the indices `0 .. N-1` |
| `--all` | the indices `0 .. emit_n-1`, with `emit_n` from the benchmark's `run_policy.json` |
| `--force` | regenerate instances that are already on disk (default: leave them alone) |

Exactly one of `--ids`, `--n`, `--all` is required. The script imports the benchmark's
`generator.py` and calls `generate_instance(index, root)` once per index with
`root = $COMPARE_WORK/instances/<slug>/_cmp`. For every index the generator writes:

    _cmp/variables/instance_<index>/variable_configs.json   the declared prompt variables: [{name, var_file, ...}]
    _cmp/variables/instance_<index>/<var_file>.py           their values, as Python assignments
    _cmp/variables/instance_<index>/instance_result.json    the gold record (never shown to an agent)
    _cmp/variables/instance_<index>/data/                   files staged for the agent (optional)
    _cmp/task_signatures/task_signature_instance_<index>.json   {"spec": {"output": [{"name": ...}, ...]}}

An instance counts as materialized when its gold record and its task signature exist. A generator
that raises, or that writes neither file, leaves nothing behind for that index and the exit
status is 1. The first call downloads the dataset (network; `HF_TOKEN` for a gated dataset).

An instance index is a position in the row order of the dataset at the adapter's pinned revision.
The id lists of the paper are lists of these indices.

`benchmarks/<slug>/paper_sample.json` is the ids file of the paper's row. The rule for a JSON
object is: the indices are read from `instance_index` when the object has that key, otherwise from
`ids`. GISA's file keeps the benchmark's own question ids in `ids` and gives the indices in
`instance_index`; the other files hold the indices in `ids`.

The same file lists, under `emit_options`, what produces the setting of the paper's row. Each
entry names the step it belongs to:

| entry | meaning |
|---|---|
| `materialize: NAME=value` | an environment variable to set when the instances are materialized |
| `emit_tasks: <options>` | options to add to the emit command |
| `tool: <command>` | a command to run after the emission (a builder in the benchmark's `tools/` folder) |
| `run_stages: <options>` | options to add when the tasks are run |

An empty list means the defaults of every step. `emit_note`, when present, says what has to be in
place before the steps can run (files that the repository does not include, a service, a mount).

## Step 2: emit

    python -m compare.harness.emit_tasks <slug> [--n N | --only I,J,...] [--out DIR]
        [--web-mode MODE] [--corpus-mount CONTAINER_PATH] [--prompt-form v1|v2] [--network MODE]
        [--org ORG] [--no-manifest]

| option | default | meaning |
|---|---|---|
| `<slug>` | | folder name under `benchmarks/` |
| `--n N` | `emit_n` of the run policy, else 20 | emit the first N materialized instances. Refused when the instances are stratified (for example by `split` or `domain`) and the prefix would leave out a whole stratum |
| `--only I,J,...` | | emit exactly these indices; overrides `--n` |
| `--out DIR` | `$COMPARE_WORK/tasks/<slug>` | output folder; each task goes to `DIR/<slug>-<index, 5 digits>/` |
| `--web-mode MODE` | `web_mode` of the run policy | a declared variant: replaces `web_mode` for this emission only. The prompt sentence and `network_mode` both follow it |
| `--corpus-mount PATH` | | tells the agent that a read-only corpus is mounted at `PATH` in the container, in place of the staging sentence. Pair it with `run_stages.py --mount-ro HOST:PATH` |
| `--prompt-form v1\|v2` | `v2` | `v2` builds the prompt as described below: hand-written network sentences are stripped from the instance's `instructions` and the generated staging and network paragraph is added. `v1` leaves the `instructions` as the generator wrote them and adds no paragraph, so the prompt says about staged files and the network only what the generator says; it cannot be combined with `--corpus-mount` |
| `--network MODE` | from `web_mode` | overrides the agent's `network_mode` (`public`, `no-network`, `allowlist`) without changing the prompt. For debugging; `check_web_policy.py` will report the disagreement |
| `--org ORG` | `stanford` | organization prefix of the task name in `task.toml` (`ORG/<slug>-<index>`). It is part of the task digest; the default is the prefix of the tasks behind the paper's numbers |
| `--no-manifest` | | do not register the tasks in the dataset manifest |

A task folder contains:

    instruction.md            the prompt
    task.toml                 limits and network policy per phase
    environment/Dockerfile    the image; environment/data/ holds the staged files
    tests/                    gold.json, meta.json, check.py, test.sh, evaluator.py and the modules it imports
    solution/solve.sh         the oracle: writes the gold answer in the task's own output fields

**The prompt** is built in a fixed layout (shown for prompt form v2; form v1 removes nothing in
part 1 and has no part 2):

1. the instance's `instructions` variable, with any hand-written sentence about the network removed;
2. one generated paragraph: a staging sentence (data is staged under `data/`, or nothing is
   staged, or the `--corpus-mount` sentence) followed by the network sentence of the `web_mode`
   (or, when the policy has `tool_hosts`, a sentence that names the reachable services);
3. one `## <Variable Name>` section per variable, in the policy's `prompt_order`, else in the
   default order `claim, question, query, table_caption, table_markdown, context, passage,
   options, label_options`; remaining variables follow in their declared order;
4. `## What to produce`: "Write your answer to `/workspace/answer.json` as a single JSON object",
   the output field names of the task signature, and the answer format (the instance's
   `answer_format` plus the policy's `answer_format_note`).

**The network policy** is one field, `web_mode`, translated in three places that must agree:

| `web_mode` | agent phase in `task.toml` | sentence in the prompt | agent's own web tool (set by `run_stages.py`) |
|---|---|---|---|
| `none` | `allowlist` (the model endpoint only; the host is added at run time) | no network access | off |
| `corpus_retrieval` | `allowlist` | no network access; everything is staged with the task | off |
| `open_web` | `public` | live network access, may search and fetch | on |

`no-network` is never used for the agent phase because the model itself is reached over the
network. The environment phase (image build, agent installation) is always `public`. The verifier
phase follows the agent phase, except that it is `public` when the scorer imports an LLM or HTTP
client (`openai`, `anthropic`, `litellm`, `google`, `httpx`, `requests`) or the generator summary
sets `verifier_needs_network`. Keys for a judge are never written into a task; they are passed
at run time with `--ve`.

**The image.** The Dockerfile starts from a base image pinned by digest, installs the pip
packages the scorer imports (inferred from `evaluator.py`) together with `environment_pip`,
installs `environment_apt`, and copies `data/` to `/workspace/data` when the instance stages
files.

**The verifier.** `tests/test.sh` runs `tests/check.py`, which loads the agent's
`/workspace/answer.json`, calls the benchmark's `evaluate()`, and writes
`/logs/verifier/reward.json` (one number) and `detail.json` (the answer and the full scorer
record). `tests/` is copied into the container only after the agent phase, so the gold answer is
never present while the agent works.

**Refusals.** The emitter does not write a task whose prompt would carry no task: every variable
failed to load, or a variable is a path to a file that is not staged. Refused tasks are reported
on standard error and are not on disk. It writes no task at all when the benchmark folder has no
`evaluator.py`, or when `evaluator.py` imports a scorer module (`_official_*.py` and similar)
that is not in the folder: the tasks could not be built or graded. A few scorer files are not
included in the repository; the README of the benchmark says which, and where they come from.

**The manifest.** When a `dataset.toml` exists beside the output folder (create one with
`harbor init <org>/<name> --dataset --output-dir $COMPARE_WORK/tasks`), the emitter registers the
tasks in it with `harbor add`, which records one content digest per task. The `manifest` stage of
`run_stages.py` later verifies that the tasks on disk still have these digests. The `harbor`
executable is taken from the `HARBOR` variable, else from `PATH`.

## Step 3: check

**`check_web_policy.py`** compares, per benchmark: `web_mode` in the run policy, `network_mode`
in the first emitted `task.toml`, and what the prompt says (closed, open, restricted to named
services, nothing staged). It also fails a policy without `web_mode_source`, a `corpus_retrieval`
benchmark without staged data, and a `tool_hosts` list that the prompt does not name. Exit
status 2 means that at least one benchmark contradicts itself.

    python -m compare.harness.check_web_policy [--benchmark SLUG] [--specs DIR] [--tasks DIR]
        [--task-set NAME] [--agent codex|claude-code] [--task-set-prefix PREFIX]

| option | default | meaning |
|---|---|---|
| `--benchmark SLUG` | all benchmark folders | check one benchmark |
| `--specs DIR` | `benchmarks/` | folder of benchmark folders |
| `--tasks DIR` | `$COMPARE_WORK/tasks` | folder of emitted task sets |
| `--task-set NAME` | the slug | with `--benchmark`: the folder under `--tasks` that holds the task set, for a set that a benchmark tool builds from the emission (`biomni_eval1_datalake`) |
| `--agent` | `codex` | `claude-code` checks the benchmarks of `compare/coding_agents/claude_code/second_configuration.json` against that agent's web-tool switch |
| `--task-set-prefix PREFIX` | empty | with `--agent claude-code`: the task set of a benchmark is `<tasks>/<PREFIX><slug>` |

**`check_delivery.py`** builds the image of one task per benchmark (`--all`: of every task) and
checks two things that the oracle and nop stages cannot see: every entry staged under
`environment/` exists in `/workspace` inside the container, and `instruction.md` contains every
variable the generator declared (read back from `$COMPARE_WORK/instances`). It writes
`environment_record.json` beside the tasks: image id, base image, Python version and the
installed package list.

    python -m compare.harness.check_delivery <task folder or folder of tasks> [--all]

**`preflight_allowlist.sh`** starts Harbor's egress sidecar in allowlist mode with one allowed
host and tries DNS and TLS to that host from inside its network namespace. The host is the first
argument, else the host of `OPENAI_BASE_URL`. Exit 0: allowlist tasks can reach the endpoint.
Exit 1: they cannot (the output separates a DNS failure from a blocked connection). Exit 2: the
check could not run.

    compare/harness/preflight_allowlist.sh [HOSTNAME]

## Fixed on purpose

These values are literals in `emit_tasks.py`. They are the paper's conditions, and
they are part of every task's content digest. Change them only to define a new experiment, and
then re-emit every task.

| what | value |
|---|---|
| agent time limit | 900 s per task |
| CPU and memory | 1 CPU, 2048 MB |
| image build time limit | 600 s |
| verifier time limit | 300 s, unless `generator_summary.json` sets `verifier_timeout_sec` (none of the 20 benchmarks of the paper sets another value) |
| base image | `python@sha256:7a8b475003c4fe15a2cd4e55e5cfc2f3560bdc9333d624f24cdd6d4340fd7a17` (a `python:3.12-slim` image, pinned by digest) |
| prompt layout | the four parts above, the three network sentences, the two staging sentences, the default section order, the two prompt forms |
| answer location | `/workspace/answer.json`, one JSON object with the output fields of the task signature |
| `tests/check.py`, `tests/test.sh` | the same text in every task, comments included |
| task name | `<org>/<slug>-<index, 5 digits>`, version `1.0.0`, `--org` default `stanford` |

## Things that change results

The first group concerns the tasks, the second the run, the third the scoring.

**Tasks**

1. **Instance indices are positions.** An index is a row position in the dataset at the adapter's
   pinned revision. A different pin, filter, split or sort order shifts every id without an
   error, and an id list then selects other instances.
2. **The prompt form.** In form v2 the emitter writes the staging and network paragraph and
   strips hand-written network sentences; in form v1 it does neither, and the prompt keeps the
   generator's own sentences about staged files and the network. The two forms of a task differ
   in `instruction.md` only: the instance, the gold record and the scorer call are the same. The
   `emit_options` of each `benchmarks/<slug>/paper_sample.json` name the form of the paper's row.
3. **Prompt layout.** `prompt_order` (or the default order), the `answer_format_note`, the
   sentence that names `/workspace/answer.json` and the output field names are all part of the
   prompt. Section order matters where a benchmark's own text refers to its layout: OOLONG's
   questions say "In the above data", so its context has to precede the question.
4. **A task digest changes with any byte.** This includes `--org`, the base-image digest, the pip
   line, the text of `task.toml` and `check.py`, and the scorer files copied from the benchmark
   folder, comments included. Two emissions have equal digests only if the emitter, the
   benchmark folder and the materialized instance are all byte-identical.
5. **Scorer dependencies are inferred.** The pip line comes from the imports of `evaluator.py`
   (with a short alias table, for example `sklearn` to `scikit-learn`) plus `environment_pip`.
   An import added to a scorer changes the image; a package the scorer needs but imports lazily
   has to be listed in `environment_pip`. Versions are not pinned, so the pip layer resolves at
   build time and two builds on different dates can install different versions;
   `check_delivery.py` records what was installed.
6. **The verifier's network** is `public` only when the scorer's imports or
   `verifier_needs_network` say so. An LLM-judge scorer whose client is not detected runs without
   a network and cannot grade.
7. **Agent limits** are the literals listed above; they are not read from the policy.

**Run**

8. **Agent version.** Without a version Harbor installs the latest CLI of the agent. The Codex
   adapter pins the paper's version (0.149.1) unless `--agent-version` or
   `--ak version=` says otherwise; the Claude Code configuration records 2.1.319.
9. **Reasoning effort.** Harbor's Codex agent defaults to `high`; `run_stages.py` passes
   `medium`, the setting of the paper. A Codex provider file that sets `model_reasoning_effort`
   overrides the flag.
10. **The agent's own web tool** is executed by the model provider and does not pass through the
    container's egress control. `run_stages.py` derives it from `web_mode` and turns it off for
    anything but `open_web`. A direct `harbor run` leaves the agent's default.
11. **Model id.** Harbor's Codex agent sends only the last path segment of `--model` to the
    endpoint, while `result.json` records the id as typed.
12. **Prompt transport and Harbor version.** With patch 0001 a Codex prompt longer than 125 KB
    after quoting travels through standard input; below that the command is byte-identical to
    unpatched Harbor. Patch 0002 changes the transport of every Claude Code prompt. The patches
    are written against Harbor 0.20.0 at one commit and also apply to the 0.21.0 wheel
    (`compare/third_party/harbor/README.md`). The Docker builder setting (`--docker-buildkit`) does
    not change a task but changes how images are built and cached.

**Scoring**

13. **Ungraded is not a zero.** `check.py` exits with status 3 when the scorer reports its
    headline metric as `None` and with status 4 when the scorer raised. `test.sh` still exits 0
    and `reward.json` already holds 0.0, so Harbor records a reward of 0 and no error; the
    scorer's record in `detail.json` is what shows that the trial was not graded.
    `aggregate.py` reports every trial that carries
    no scorer record, because a headline over such trials rests on the reward alone and not on
    the labels the metric needs.
14. **Which scorer computes the headline.** `aggregate.py` uses the scorer copy inside the task
    (`tests/evaluator.py`) unless `--prefer-spec` selects the one in `benchmarks/<slug>/`. The two
    differ whenever the scorer was edited after the tasks were emitted.
15. **One attempt per instance, and which trial counts.** Each instance gets one attempt
    (`run_stages.py -k 1`, the default). A trial that was lost to infrastructure is run again on
    the same task id: its first attempt never happened. Every other trial is the agent's attempt
    and counts as it is; nothing is run again because of what the agent did. The rule that
    separates the two:

    | the trial | class | what happens |
    |---|---|---|
    | the image could not be built, the environment did not start, the agent was never installed (`AgentSetupTimeoutError` and the other set-up errors) | lost to infrastructure | run again on the same id |
    | the endpoint refused the calls (rate limit, capacity, API errors) and the trial ended **before an answer was delivered** | lost to infrastructure | run again on the same id |
    | a timeout **without an answer** in which the endpoint kept the agent waiting (Codex through the usage meter: a 429 wait inside the trial's window, `rerun/lib_meter.py`; Claude Code: API retries or errors in its stream, or no model reply at all) | lost to infrastructure | run again on the same id |
    | the trial did not run under the configuration: another model answered (Claude Code's refusal fallback, which the adapter turns off), or the agent searched the web on a benchmark whose web tool is off (`audit_web_search.py`; `run_stages.py` sets the switch, so this concerns jobs started another way) | not an attempt of the configuration | run again on the same id under the configuration |
    | an answer was delivered (`verifier/detail.json:answer` is not empty), whatever ended the trial afterwards | the agent's attempt | counts |
    | a wrong answer, no answer, a refusal by the model, a give-up, a timeout without endpoint trouble, a non-zero exit after real work, a context or output limit | the agent's attempt | counts |

    The rule is `rerun/lib.py:is_infra` for Codex and `compare/coding_agents/claude_code/infra.py`
    for Claude Code; `compare/coding_agents/<agent>/adapter.py:classify` returns `infra` for the
    first group and `ok` for the second. `python -m compare.harness.rerun.lib infra <job>` lists
    the ids to run again, `rerun/lib.py subset` copies their task folders into a new task set,
    and `rerun/merge_scores.py` (`python -m compare score merge`) takes, per task, the FIRST trial
    in the order the jobs are given that was not lost to infrastructure. A later trial of a task
    that already has a counted trial is an extra attempt: it is not counted, and the output lists
    the task under `tasks_with_extra_attempts_ignored`. Harbor's own `--max-retries` is not used,
    because Harbor deletes the trace of the attempt it retries.
16. **Attempts.** One attempt per instance (`-k 1`) is the setting of the paper; `-k policy`
    takes the benchmark's own `k` and produces numbers that are not comparable with it.
