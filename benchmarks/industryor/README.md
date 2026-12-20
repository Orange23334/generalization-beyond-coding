# IndustryOR

IndustryOR measures whether a system can turn an industrial optimization problem stated in natural
language into a mathematical model and solver code that reach the correct optimal value. Its 100
problems cover linear, integer, mixed-integer, nonlinear and other programs at three difficulty
levels.

A task looks like this (made-up illustration): "A workshop makes two products on three machines
with limited weekly hours; each product has a unit profit and a minimum order. Find the production
plan that maximizes profit."

## Data

| | |
|---|---|
| Source (primary answer key) | `https://github.com/junbolian/ReLoop`, file `data/IndustryOR_fixedV2.jsonl` |
| Pinned revision | commit `176a79072312db335aaab5169301d98d118a2380` |
| Source (later answer key) | `https://huggingface.co/datasets/CardinalOperations/IndustryOR`, file `IndustryOR.json`, revision `b00811923f167cdf4ae1677c33cd61d4eea78f48` |
| License stated by the authors | IndustryOR: CC BY-NC 4.0 (dataset card). ReLoop's copy sits in a repository under the "ReLoop Research and Education License 1.0" |
| Instances | 100, in upstream order |

No data is included in this repository. `materialize` downloads both files into
`$COMPARE_WORK/datasets/industryor/`; you use them under the terms above, which for IndustryOR
exclude commercial use. `generator_summary.json` lists the SHA-256 digests of the files used for the
paper.

Two answer keys are carried. The benchmark's Hugging Face release rewrote ten of the 100 answers
(ids 1, 7, 17, 22, 29, 40, 47, 85, 91, 98) after ReLoop was evaluated; the questions did not change.
The primary key (`ground_truth`) is the original one, which ReLoop's file reproduces and which its
published score uses; the later key (`ground_truth_current`) gives a secondary accuracy.

## The paper's row

The row uses all **100** instances, scored against the original answer key.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize industryor --ids benchmarks/industryor/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks industryor --prompt-form v1` (the `emit_options` of that file).

## Metric and scorer

The score is **execution accuracy**: the reported optimal objective value is correct when it lies
within a relative tolerance of 1e-6 of the reference (`|pred - truth| / max(|truth|, 1e-12) < 1e-6`,
or `|pred| < 1e-6` when the reference is 0). This is ReLoop's rule and epsilon for this benchmark.
The scorer is deterministic; no judge model is used. The agent returns a mathematical model, Python
code and the objective value; only the objective value is scored, and the evaluator records whether
a model and code were supplied. `aggregate()` also reports the accuracy against the later answer key
and the number of answers that could not be parsed as a number.

## Web access and resources

`web_mode` is `none`: no web search, and the container reaches only the model endpoint. No host
allowlist beyond that applies.

The task image installs two solver packages at build time, because the agent cannot install anything
once the network is closed: `pulp` (which bundles the CBC solver) and `gurobipy`. `gurobipy` is
proprietary software of Gurobi Optimization; the pip package runs under Gurobi's size-limited
license without a key, which is enough for problems of this size, and its use is subject to Gurobi's
license terms. No index, database, corpus or GPU is needed.

## SOTA agent

ReLoop, `https://github.com/junbolian/ReLoop.git`, commit `176a79072312`. The recipe is in
`sota_agents/reloop/`.

## Commands

```bash
python -m compare.harness.materialize industryor --n 3
python -m compare emit industryor
python -m compare run --tasks $COMPARE_WORK/tasks/industryor --agent codex --model $BACKBONE_MODEL
```

## Files

| File | Content |
|---|---|
| `dataset_adapter.py` | downloads and caches both source files, loads one problem with both answer keys |
| `generator.py` | `generate_instance(index, benchmark_root)`: problem statement, instructions, task signature, grading record |
| `evaluator.py` | `evaluate(...)` and `aggregate(...)`; contains ReLoop's tolerance rule (see below) |
| `run_policy.json` | web mode, attempts per instance, number of instances to emit, the paired SOTA agent |
| `benchmark_spec.json` | identifiers and source addresses |
| `generator_summary.json` | verifier and agent packages, source digests, the score of solvers that do no work, limitations |

## Third-party content

The function `pass_check` in `evaluator.py` is adapted from `run_ablation.py` of ReLoop
(`https://github.com/junbolian/ReLoop`, commit `176a79072312db335aaab5169301d98d118a2380`), which is
distributed under the "ReLoop Research and Education License, Version 1.0" (Copyright (c) 2025 Junbo
Jacob Lian and contributors). The header of `evaluator.py` carries the license text.
