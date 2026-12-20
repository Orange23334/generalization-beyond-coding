# ChemBench

ChemBench measures chemical knowledge and reasoning on 2,785 questions in nine topics, from
analytical, organic and physical chemistry to materials science, chemical preference, and toxicity
and safety. 2,542 questions are multiple choice and 243 ask for a number.

A task looks like this (made-up illustration): "Which of the following solvents are polar aprotic?
A. water  B. acetone  C. ethanol  D. dimethyl sulfoxide", answered with the letters of all correct
options.

## Data

| | |
|---|---|
| Source | `https://huggingface.co/datasets/jablonkagroup/ChemBench`, nine topic configs, one parquet file each |
| Pinned revision | `6e1d25748952393f44e35b8e85bbe567246a6430` (the adapter checks the SHA-256 of every file) |
| License stated by the authors | MIT (dataset card) |
| Instances | 2,785, ordered by topic and question id; topic sizes range from 40 to 1,000 |

No data is included in this repository. `materialize` downloads the nine files into
`$COMPARE_WORK/datasets/chembench/` (or into `$CHEMBENCH_CACHE` when that variable is set); you use
them under the terms above. Every row of the dataset carries a canary string, which exists so that
the data is not memorised from the open web; the string is never written into a task. The gold
answers stay in `instance_result.json` and are never shown to the agent.

## The paper's row

The row uses **330** of the 2,785 instances: a sample of 280 stratified by topic and question kind,
plus a disjoint sample of 50.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize chembench --ids benchmarks/chembench/paper_sample.json` materializes exactly these instances. The prompts of the row are the default emission, `python -m compare.harness.emit_tasks chembench` with no further option (the `emit_options` of that file are empty).

## Metric and scorer

The score is **accuracy** under ChemBench's own `all_correct` rule, micro-averaged over questions:

- multiple choice: the set of answered letters must equal the set of correct options exactly, so a
  partly right selection is wrong;
- numeric: the answer must equal the reference exactly; there is no tolerance.

The scorer is deterministic: `evaluator.py` calls `all_correct` from ChemBench's `metrics.py`
(release 0.3.0), shipped unchanged as `_official_chembench_metrics.py`. No judge model is used. An
unanswered question scores 0 and stays in the denominator. `aggregate()` reports the overall score,
the score per topic and per question kind, and the score without the 1,000 `chemical_preference`
questions (which ask for a medicinal chemist's preference between two molecules and which, according
to the benchmark's authors, models answer near chance). A single random letter scores 28.6% on the
full set.

## Web access

`web_mode` is `open_web`: the coding agent runs with an open network and with web search enabled, and
no host allowlist applies. This follows the benchmark's own setting, which evaluates tool-augmented
systems with web search; S1-NexusAgent has web search as well. The dataset and its scorer repository
are public, so with the web open an agent can reach the answer key. The paper scans the trajectories
of both agents for these sources (`huggingface.co/datasets/jablonkagroup/ChemBench`,
`github.com/lamalab-org/chembench`) and for pages that give a question's answer; its appendix on
leakage control describes how an affected instance is handled.

## Resources

No index, database, corpus or GPU is needed. The verifier needs `numpy` and `loguru` (installed in
the task image).

## SOTA agent

S1-NexusAgent, `https://github.com/CASIA-LM/S1-NexusAgent`, commit `be56be5e22b2`. The recipe is in
`sota_agents/s1_nexusagent/`.

## Commands

```bash
python -m compare.harness.materialize chembench --n 3
python -m compare emit chembench
python -m compare run --tasks $COMPARE_WORK/tasks/chembench --agent codex --model $BACKBONE_MODEL
```

The instances are ordered by topic, so a prefix is not a sample of the benchmark.

## Files

| File | Content |
|---|---|
| `dataset_adapter.py` | downloads the nine pinned parquet files, checks their digests, loads one question |
| `generator.py` | `generate_instance(index, benchmark_root)`: question, lettered options, the answer format |
| `evaluator.py` | `evaluate(...)` and `aggregate(...)` around the official metric |
| `_official_chembench_metrics.py` | third-party: ChemBench's `metrics.py`, unchanged (see below) |
| `run_policy.json` | web mode, attempts per instance, number of instances to emit, the paired SOTA agent |
| `benchmark_spec.json` | identifiers and source addresses |
| `generator_summary.json` | instance counts per topic and kind, verifier packages, source digests, the score of solvers that do no work, limitations |

## Third-party content

`_official_chembench_metrics.py` is `src/chembench/metrics.py` of ChemBench
(`https://github.com/lamalab-org/chembench`, PyPI release 0.3.0, MIT, Copyright (c) 2024 ChemBench
maintainers), not modified; an origin header is the only addition.
