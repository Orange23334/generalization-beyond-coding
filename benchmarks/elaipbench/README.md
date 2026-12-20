# ELAIPBench

ELAIPBench (Expert-Level AI Paper Benchmark) measures the understanding of AI research papers:
each instance is a multiple-choice question written by experts about one full paper, and
answering it requires reasoning over the paper, not lookup of a sentence. Questions have one
correct option (SA-MCQ) or two to three (MA-MCQ). (A made-up illustration: "Which of the
following explain why the method of the paper fails on long inputs? (A) ... (B) ... (C) ...
(D) ...")

| | |
|---|---|
| Paper row | ELAIPBench, n = 403: the full test set |
| Instance ids of the paper row | `paper_sample.json`; `python -m compare.harness.materialize elaipbench --ids benchmarks/elaipbench/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks elaipbench --prompt-form v1` (the `emit_options` of that file) |
| Full set | 403 questions over 137 papers (88 SA-MCQ, 315 MA-MCQ) |
| Metric | exact match on the selected options, deterministic parser, no judge model |
| Web for the coding agent | no (`web_mode: none`) |
| SOTA agent | AgentSPEX, https://github.com/ScaleML/AgentSPEX at commit `b36677cee53e` (recipe: `sota_agents/agentspex/`) |

## Data

- address: https://huggingface.co/datasets/KangKang625/ELAIPBench, file `elabench.jsonl`
- revision: the adapter reads the `main` branch (`resolve/main`); no revision is pinned. The file
  used for the paper has sha256
  `a92c7ad68c802e38c2637ee47b4f2fdf24454faf417c88b5e66b099e9d8507fa`; the adapter checks the row
  count (403), not the digest, so compare the digest yourself after the download.
- license: MIT, as stated on the dataset card

This repository contains no ELAIPBench data. `dataset_adapter.py` downloads the file the first
time an instance is materialized and stores it as
`$COMPARE_WORK/datasets/elaipbench/elabench.jsonl`. By running the materializer you download the
data under the license above.

## Task format

The prompt holds the question type, the question with its lettered options, the full text of the
paper (median about 61,000 characters, at most about 156,000), and the benchmark's own answer
instruction, quoted from AgentSPEX. Each dataset row also names the passage the question was
written from; that passage is not given to the agent, because finding the evidence is part of
the task. Nothing is staged as a file.

## Scoring

`evaluator.py` parses the final answer with the answer parser of the AgentSPEX benchmark runner
(`src/benchmarks/elaipbench/evaluate.py`, Apache-2.0; a full copy is `_official_parser.py`) and
compares the parsed letters with the gold answer: one letter for SA-MCQ, the sorted set of
letters for MA-MCQ, where any missing or extra letter scores zero. The parser is not widened: a
single-answer reply must carry the phrase the instruction asks for ("The correct answer is
(X)"), so a bare letter does not parse. An unparseable or missing answer counts as wrong; the
accuracy over parsed answers only is reported beside the headline. The scorer needs no network
and no credentials.

The answer is read from the field `final_answer` of the answer file. As in the paper, an answer
that the coding agent gave in its final message without writing the answer file is scored from
that message; `python -m compare score` applies this rule when it collects the results, not this
folder.

## Running the coding agent

The agent's container is empty; its network policy admits the model endpoint and nothing else,
and its web search tool is off. No index, database, GPU or large corpus is needed.

    python -m compare.harness.materialize elaipbench --n 3
    python -m compare emit elaipbench
    python -m compare run --tasks $COMPARE_WORK/tasks/elaipbench --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and reads the dataset file, returns one question with its paper; holds the two answer instructions |
| `generator.py` | writes one instance (question type, question, paper, answer instruction, gold record) |
| `evaluator.py` | the AgentSPEX answer parser with `evaluate()` for one answer and `aggregate()` for a run |
| `_official_parser.py` | the AgentSPEX file the parser comes from, copied verbatim (Apache-2.0) |
| `run_policy.json` | network mode, instance counts, metric, the paired SOTA agent |
| `generator_summary.json` | source digests, scores of solvers that do not read the paper, limitations |
| `benchmark_spec.json` | name and source addresses |
