# FrontierScience (Research track)

FrontierScience-Research measures whether a system can solve PhD-level, open-ended sub-problems of
scientific research in physics, chemistry and biology. Each answer is a long-form derivation, and it
is graded against a 10-point expert rubric that also credits the intermediate reasoning steps.

A task looks like this (made-up illustration): "Derive the steady-state concentration profile of a
reactant diffusing into a thin catalytic film and state the assumptions you rely on."

## Data

| | |
|---|---|
| Source | `https://huggingface.co/datasets/openai/frontierscience`, file `research/test.jsonl` |
| Pinned revision | `25ed67db7da8f4591484e764008ff585544f5a30` |
| License stated by the authors | Apache-2.0 (dataset card) |
| Instances | 60 rows (59 unique tasks: one row is published twice), 20 per subject |

The adapter also downloads `research_train.jsonl` and `research_test.jsonl` from
`https://github.com/zhentingqi/EoM` (branch `main`, directory
`third_party/benchmarks/frontier-science-research/data/`; EoM states MIT in its README). They are
used only to mark which rows belong to the split of EoM, an earlier system evaluated on this track.

No data is included in this repository. `materialize` downloads the three files into
`$COMPARE_WORK/datasets/frontierscience_research/`; you use them under the terms above.
`generator_summary.json` lists the SHA-256 digests of the files used for the paper.

The `answer` field of the dataset is the rubric, not a gold answer. The rubric is written to
`instance_result.json` for the scorer and is never shown to the agent.

## The paper's row

The row FrontierScience uses **15** of the 60 instances: a 25% sample stratified by subject, in which
one question, whose rubric a trace reached on the web, is replaced by a seeded draw (trace
screening). The appendix of the paper also reports an enlarged sample of 58 instances.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize frontierscience_research --ids benchmarks/frontierscience_research/paper_sample.json` materializes exactly these instances. The prompts of the row are the default emission, `python -m compare.harness.emit_tasks frontierscience_research` with no further option (the `emit_options` of that file are empty).

## Metric and scorer

The score is the **rubric pass rate**: an LLM judge scores the answer against the rubric on a scale
from 0 to 1, and an answer passes at 7 of 10 points or more. `evaluator.py` makes one judge call per
instance with the rubric-judge prompt of EoM (see "Third-party content"), and `aggregate()` reports
the pass rate, the rate over the 59 unique tasks, the mean points, a per-subject breakdown, and the
rate under EoM's own protocol (its 19-task split at 5 of 10 points).

The judge is a model, not a deterministic scorer. The paper's judge is `gpt-5` at high reasoning
effort. The scorer reads, from the verifier's environment:

- `OPENAI_API_KEY`, `OPENAI_BASE_URL`: the endpoint that serves the judge;
- `FRONTIERSCIENCE_JUDGE_MODEL` or `JUDGE_MODEL`: the judge model (default `gpt-5`);
- `FRONTIERSCIENCE_JUDGE_EFFORT`: the reasoning effort of the judge call (default `high`, as in the
  paper; an empty value sends no effort);
- `FRONTIERSCIENCE_EVALUATOR_MODE=preflight`: a dry run that makes no judge call.

An empty answer scores 0 without a judge call. When the judge cannot be reached, the verdict is marked
`stage: preflight` and is not counted as a score. Scores from different judge models are not
comparable.

## Web access

`web_mode` is `open_web`: the coding agent runs with an open network and with web search enabled, and
no host allowlist applies. FrontierAgent's published score is open book as well. Because the tasks and
their rubrics are public, an agent with web access can reach the rubric it is graded on; the paper
screens every trajectory for this and removes or replaces affected instances.

## Resources

No index, database, corpus or GPU is needed. The verifier needs network access to the judge endpoint.

## SOTA agent

FrontierAgent (the released scaffold of Apodex 1.1, Agent Team mode),
`https://github.com/ApodexAI/FrontierAgent`, commit `9e533db6f6c3`. The recipe is in
`sota_agents/frontieragent/`.

## Commands

```bash
python -m compare.harness.materialize frontierscience_research --n 3
python -m compare emit frontierscience_research
python -m compare run --tasks $COMPARE_WORK/tasks/frontierscience_research --agent codex --model $BACKBONE_MODEL
```

## Files

| File | Content |
|---|---|
| `dataset_adapter.py` | downloads and caches the source files, loads one row, marks duplicates and EoM's split |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the task variables, the task signature and the grading record |
| `evaluator.py` | `evaluate(...)` (one judge call) and `aggregate(...)` |
| `run_policy.json` | web mode, attempts per instance, number of instances to emit, the paired SOTA agent |
| `benchmark_spec.json` | identifiers, names and source addresses |
| `generator_summary.json` | instance count, source digests, the measured score of solvers that do no work, limitations |

## Third-party content

`evaluator.py` contains the rubric-judge prompt of EoM, copied unchanged, and a reply parser adapted
from EoM (`https://github.com/zhentingqi/EoM`, commit `d608a2874340d08b5564cb16d558ffcefa5996a3`,
`hayekmas/adapters/researchworld/`; MIT as stated in its README and `pyproject.toml`).
