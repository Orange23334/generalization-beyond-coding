# Test of Time (ToT-Semantic)

Test of Time measures temporal reasoning over synthetic facts: each prompt lists the dated
relations of an invented graph of entities and asks one question about them. The questions cover
eight types, such as what held at a given time, which event came first, or how long a relation
lasted. (A made-up illustration: "E12 was the R3 of E40 from 1990 to 1994. ... When did E12 stop
being the R3 of E40?")

| | |
|---|---|
| Paper row | Test of Time, n = 280: a 10% sample of the 2,800 questions, one question per question type x graph generator x fact ordering (seed 20260822) |
| Instance ids of the paper row | `paper_sample.json`; `python -m compare.harness.materialize test_of_time --ids benchmarks/test_of_time/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks test_of_time --prompt-form v1` (the `emit_options` of that file) |
| Full set | 2,800 questions (`tot_semantic`, split `test`): 8 question types x 350 |
| Metric | exact match, no judge model |
| Web for the coding agent | no (`web_mode: none`) |
| SOTA agent | REMem-I (EchoMem-I, REMem-Iterative), https://github.com/intuit-ai-research/REMem at commit `d87840be922c` (recipe: `sota_agents/remem/`) |

## Data

- address: https://huggingface.co/datasets/baharef/ToT, file `tot_semantic/test.json`
- pinned revision: `736f32150f256cc8338562b189fa03e3396ab735`
- license: CC BY 4.0, as stated on the dataset card
- sha256 of the file: `cc5750c5f2e57bb9dd76cc6e79ab35b0f30c14356585409f50d63da50b83d3a7`

This repository contains no Test of Time data. `dataset_adapter.py` downloads the file (about
29 MB) from the pinned revision the first time an instance is materialized and stores it as
`$COMPARE_WORK/datasets/test_of_time/tot_semantic_test.json`. By running the materializer you
download the data under the license above.

Only ToT-Semantic is part of this benchmark folder; ToT-Arithmetic and ToT-Semantic-Large are
different measures and are not used in the paper.

## Scoring

Test of Time publishes no scoring code, so `evaluator.py` applies the exact-match rule of the
REMem evaluation script (`examples/tot_semantic_overall_eval.py` at the pinned commit,
Apache-2.0), the code behind REMem's published score: if the prediction starts with `E`, spaces
are removed from it; then the prediction must equal the gold label byte for byte. The comparison
is case-sensitive and nothing is stripped, so an answer with a unit or stray whitespace does not
match a bare number. A variant that strips whitespace on both sides is reported as a secondary
metric (`exact_match_with_strip_secondary`).

The prompt is the benchmark's own and asks for a JSON object with `explanation` and `answer`;
only `answer` is scored. The scorer needs no network and no credentials.

As in the paper, an answer that the coding agent gave in its final message without writing
the answer file is scored from that message; `python -m compare score` applies this rule when it
collects the results, not this folder.

## Running the coding agent

The whole task is in the prompt; no file, index, database or GPU is needed. The agent's network
policy admits the model endpoint and nothing else, and its web search tool is off.

    python -m compare.harness.materialize test_of_time --n 3
    python -m compare emit test_of_time
    python -m compare run --tasks $COMPARE_WORK/tasks/test_of_time --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and reads the pinned test file, returns one row |
| `generator.py` | writes one instance (the benchmark's prompt, unchanged, and the gold record) |
| `evaluator.py` | `evaluate()` for one answer and `aggregate()` for a run (overall, per question type, per graph generator) |
| `run_policy.json` | network mode, instance counts, metric, the paired SOTA agent |
| `generator_summary.json` | source digest, scope of the build, the score of a solver that does not attempt the task (0.0) |
| `benchmark_spec.json` | name and source addresses |
