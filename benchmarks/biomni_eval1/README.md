# Biomni-Eval1

Biomni-Eval1 measures biomedical research reasoning on ten task types, among them GWAS causal-gene
identification, variant prioritization, rare-disease diagnosis, lab-bench database and sequence
questions, and CRISPR delivery selection. Every answer is a short string (a letter, a gene symbol, a
variant id or a small JSON object) that the benchmark's own scorer compares with the reference.

A task looks like this (made-up illustration): "From the genes in this locus, name the likely causal
gene for the GWAS phenotype 'serum urate level': {GENE1},{GENE2},{GENE3}."

## Data

| | |
|---|---|
| Source | `https://huggingface.co/datasets/biomni/Eval1`, file `biomni_eval1_dataset.parquet` |
| Pinned revision | `51f97feb9e377fac7384faae49046bc067283c38` (the adapter checks the file's SHA-256) |
| License stated by the authors | Apache-2.0 (dataset card) |
| Instances | 433 over ten tasks (10 to 50 per task), ordered by task name and task instance id |

No data is included in this repository. `materialize` downloads the parquet file into
`$COMPARE_WORK/datasets/biomni_eval1/` (or into `$BIOMNI_EVAL1_CACHE` when that variable is set); you
use it under the terms above. The gold answers stay in `instance_result.json` and are never shown to
the agent.

## The paper's row

The row uses **203** of the 433 instances: two disjoint 25% draws stratified by task (216 instances),
minus 13 instances removed from both agents in trace screening.

The row runs in the benchmark's official setting, the E1 data lake with open web access. The
section "Web access and resources" gives the commands in order; the instance ids are in
`paper_sample.json`, whose `emit_options` list the same steps.

## Metric and scorer

Each answer scores 1 or 0 under Biomni's own per-task rule, and the row reports the share of correct
answers. The scorer is deterministic: `evaluator.py` calls `_compute_reward` of Biomni's
`biomni/eval/biomni_eval1.py`, shipped unchanged as `_official_biomni_eval.py`. No judge model is
used. Two things differ from calling upstream directly:

- the gold answer comes from the pinned dataset through `instance_result.json`, because upstream's
  class downloads the dataset, unpinned, when it is constructed;
- for the 100 `lab_bench_*` questions, whose own text demands the answer inside
  `[ANSWER]...[/ANSWER]` tags, the tags are removed before the comparison, because upstream compares
  the raw string.

`aggregate()` reports the mean over instances (`overall_avg`, the headline of the benchmark's own
table), the mean of the per-task means, per-task results, and the mean without
`patient_gene_detection` (that task is scored by intersection with no precision penalty, so a solver
that submits every candidate gene gets full marks on it).

## Web access and resources

**The paper's setting: the benchmark's official one, the data lake plus open web.** The coding agent
has Biomni's E1 data lake, mounted read-only at `/data/biomni_data/data_lake`, and open web access:
every phase of a task is `public`, the agent's own web search is on, and there is no host allowlist.
The prompt states both facts in one place: "A read-only copy of Biomni's data lake is mounted at
`/data/biomni_data/data_lake` (it is large, so list it before reading and open only what the question
needs). You have live network access and may search the web and fetch pages. Use it where it helps;
it is part of this task, not a workaround." The top level of `run_policy.json` records this setting
(`web_mode: open_web`, `corpus_mount`, `prompt_network_sentence`), and the purpose-built agent runs
under the same environment and network restrictions.

The data lake is the 76 files of the `data_lake_dict` of biomni 0.0.8, about 15 GB, served from
Biomni's public bucket `biomni-release.s3.amazonaws.com`. It is not included here; you download it
yourself under the terms of the Biomni project (`https://github.com/snap-stanford/Biomni`).
`tools/biomni_lake.py` downloads it and checks a copy against `tools/biomni_lake_files.json` (name,
size and SHA-256 of each file).

```bash
export BIOMNI_LAKE_DIR=$COMPARE_WORK/datasets/biomni_data_lake
python benchmarks/biomni_eval1/tools/biomni_lake.py download $BIOMNI_LAKE_DIR

BIOMNI_EVAL1_LABBENCH_FORMAT=letter_only \
    python -m compare.harness.materialize biomni_eval1 --ids benchmarks/biomni_eval1/paper_sample.json
python -m compare.harness.emit_tasks biomni_eval1 --prompt-form v1
python benchmarks/biomni_eval1/tools/make_datalake_tasks.py
python -m compare.harness.run_stages --tasks $COMPARE_WORK/tasks/biomni_eval1_datalake --agent codex \
    --mount-ro $BIOMNI_LAKE_DIR:/data/biomni_data/data_lake
python -m compare.harness.check_web_policy --benchmark biomni_eval1 --task-set biomni_eval1_datalake
```

- `emit_tasks --prompt-form v1` writes the generator's instruction as it is, with its sentence "Work
  it out from the question itself: no data files are staged in this container and there is no
  network." Every phase of the task is `public`, as the policy's `web_mode: open_web` declares. Without
  `--n` or `--only` it emits every materialized instance. This set is the input of the next step and
  is not run itself.
- `tools/make_datalake_tasks.py` writes `$COMPARE_WORK/tasks/biomni_eval1_datalake/` and leaves the
  source set untouched. Per task it replaces that one sentence by the two sentences quoted above and
  changes the image's `pip install pandas` to `pandas==3.0.6 pyarrow==25.0.1` (41 files of the data
  lake are parquet files). The question, the answer format, the network declared in `task.toml`, the
  gold record and the scorer are not changed. A source set in the default prompt form is refused.
- `run_stages` turns the agent's web search on, because the policy's `web_mode` is `open_web`, and
  `--mount-ro` mounts the data lake. The mount path is part of the prompt and must not change.
- `check_web_policy --task-set biomni_eval1_datalake` checks that the policy, the task's network, the
  agent's web search and the prompt agree on the data-lake set.
- The emitter's default prompt form (v2) writes an open-web prompt that names no data lake. It is
  not the paper's setting, and `tools/make_datalake_tasks.py` refuses it as a source.

**Format line of the two lab-bench tasks.** The questions of `lab_bench_dbqa` and `lab_bench_seqqa`
state their own answer form, a letter inside `[ANSWER]...[/ANSWER]` tags. The environment variable
`BIOMNI_EVAL1_LABBENCH_FORMAT`, read when an instance is materialized, selects the format line that
the prompt adds for these two tasks: `as_question` (the default) says only that case is ignored;
`letter_only` says "Answer with the LETTER of the correct choice, and nothing else. Case is ignored.",
which is the line in the prompts of the paper's row. The scorer removes the tags under both values.
Switching the value for instances that are already materialized needs `--force`.

The gold answers are a public file, so with an open network an agent can reach them. The paper scans
every trajectory and removes an instance from both agents when a trace reached a leaked answer. To
run an instance again with the leaking sites blocked, see "Blocking hosts" in
`compare/metering/README.md`.

No index, database or GPU is needed. The verifier needs `pandas` (installed in the task image).

## SOTA agent

S1-NexusAgent, `https://github.com/CASIA-LM/S1-NexusAgent`, commit `be56be5e22b2`. The recipe is in
`sota_agents/s1_nexusagent/`.

## Commands

The commands of the paper's row are those of "Web access and resources". A smoke test of the same
steps on three instances (it needs the data lake):

```bash
BIOMNI_EVAL1_LABBENCH_FORMAT=letter_only python -m compare.harness.materialize biomni_eval1 --n 3
python -m compare.harness.emit_tasks biomni_eval1 --prompt-form v1
python benchmarks/biomni_eval1/tools/make_datalake_tasks.py
python -m compare run --tasks $COMPARE_WORK/tasks/biomni_eval1_datalake --agent codex --model $BACKBONE_MODEL \
    --mount-ro $BIOMNI_LAKE_DIR:/data/biomni_data/data_lake
```

## Files

| File | Content |
|---|---|
| `dataset_adapter.py` | downloads the pinned parquet file, checks its digest, loads one row |
| `generator.py` | `generate_instance(index, benchmark_root)`: question, task name and the answer format of the task |
| `tools/make_datalake_tasks.py` | builds the task set of the official setting (data lake, open web) from an emission in prompt form v1 |
| `tools/biomni_lake.py`, `tools/biomni_lake_files.json` | downloads Biomni's data lake or checks a copy; the list of its 76 files |
| `evaluator.py` | `evaluate(...)` and `aggregate(...)` around the official scorer |
| `_official_biomni_eval.py` | third-party: Biomni's scorer, unchanged (see below) |
| `run_policy.json` | the paper's setting (open web, the data lake's mount and the prompt's sentence about both), the paired SOTA agent |
| `benchmark_spec.json` | identifiers and source addresses |
| `generator_summary.json` | instance counts per task, verifier packages, source digests, the score of solvers that do no work, limitations |

## Third-party content

`_official_biomni_eval.py` is `biomni/eval/biomni_eval1.py` of Biomni
(`https://github.com/snap-stanford/Biomni`, commit `400c1f366b96a35ca253e13c9b06c5076af41d65`,
Apache-2.0), not modified; an origin header is the only addition.
