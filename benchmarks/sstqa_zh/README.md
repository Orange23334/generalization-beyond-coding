# SSTQA (Chinese split)

SSTQA measures question answering over real-world semi-structured spreadsheets whose layout
carries meaning: hierarchical headers and merged cells. Each instance is one question in Chinese
and the one `.xlsx` workbook it is about; the agent returns the value the question asks for.
(A made-up illustration: "What is the planned budget of project X?", to be read from a table
whose header spans several columns.)

| | |
|---|---|
| Paper row | SSTQA (zh), n = 191: a 25% sample of the 764 questions, stratified by question type and difficulty (seed 20260920) |
| Instance ids of the paper row | `paper_sample.json`; `python -m compare.harness.materialize sstqa_zh --ids benchmarks/sstqa_zh/paper_sample.json` materializes exactly these instances. The prompts of the row are the default emission, `python -m compare.harness.emit_tasks sstqa_zh` with no further option (the `emit_options` of that file are empty; its `emit_note` names the dataset folder and the scorer file to put in place first) |
| Full set | 764 questions over 102 workbooks |
| Metric | accuracy, decided by a judge model (`gpt-5` with the judge prompt of ASTRA's released code) |
| Web for the coding agent | no (`web_mode: corpus_retrieval`) |
| SOTA agent | ASTRA, https://github.com/zjukg/ASTRA at commit `b12d12a5e9fe` (recipe: `sota_agents/astra/`) |

## Data

The benchmark was introduced with ST-Raptor (arXiv:2508.18190). The Chinese split used here is
distributed in the repository of the ASTRA agent:

- address: https://github.com/zjukg/ASTRA, folder `dataset/SSTQA-zh/`
- pinned revision: commit `b12d12a5e9fe011d46c2943adde75d96b3982d61`
- content: `test.jsonl` (764 rows, sha256 `9b0dd99aa77a71c4fcc93eca58d1b5bdb1eb7cb9e16745abfcdd83290c03dd63`)
  and `table/` with 102 workbooks (about 1.6 MB)
- license: the ST-Raptor repository (https://github.com/weAIDB/ST-Raptor), where the benchmark
  originates, is under the MIT License. The ASTRA repository states no license, and neither does
  the dataset card of the English release (https://huggingface.co/datasets/13515257315Tzr/SSTQA).

This repository contains no SSTQA data. You download it yourself, under the terms above, and
place the folder where the generator looks for it:

    git clone https://github.com/zjukg/ASTRA
    git -C ASTRA checkout b12d12a5e9fe011d46c2943adde75d96b3982d61
    mkdir -p "$COMPARE_WORK/datasets"
    cp -r ASTRA/dataset/SSTQA-zh "$COMPARE_WORK/datasets/sstqa_zh"

`SSTQA_SOURCE_ROOT` overrides the location. The generator raises if a row names a workbook that
is not in the folder.

## Scoring

The scorer is a judge model; there is no offline scorer, upstream or here. `evaluator.py` offers
three judge prompts, selected with `SSTQA_JUDGE_PROMPT`:

| value | prompt | used for |
|---|---|---|
| `astra_released_zh` (default) | the Chinese judge prompt of ASTRA's released code (`evaluate.py::llm_judge`) | the paper's row, for both agents |
| `astra_paper` | the English "Judge Prompt" box of the ASTRA paper (arXiv:2604.08999, appendix) | English split |
| `benchmark` | ST-Raptor's own prompt (A/B, T/F, unit-tolerant) | the benchmark's own scale |

The defaults score as in the paper: the prompt `astra_released_zh` and the judge model `gpt-5`
(`SSTQA_JUDGE_MODEL` or `JUDGE_MODEL` set the name your endpoint uses). The judge is reached through
`OPENAI_BASE_URL` and `OPENAI_API_KEY`, so the verifier needs network access to that endpoint.
No temperature is sent, because `gpt-5` accepts only its default; grading is therefore sampled
and can change slightly when the same answers are graded again. A row whose judge call fails or
whose reply is neither verdict is reported as ungraded and leaves the denominator; a missing
answer counts as wrong. ASTRA's released code decides with a substring test under which a
negative verdict also counts as correct; this evaluator reads the verdict strictly and records,
per row, whether the released test would have differed.

`_astra_judge_zh.py`, which holds the Chinese judge prompt, is not included in the repository
because it reproduces the judge prompt and the verdict line of `evaluate.py` (lines 91-102 and
114) of https://github.com/zjukg/ASTRA at commit `b12d12a5e9fe`, a project that states no
license; `evaluator.py` imports the file, so it has to be present before scoring.

## Running the coding agent

The agent works in a container that holds `data/table.xlsx` and has `openpyxl` installed. Its
network policy admits the model endpoint and nothing else, and the agent's web search tool is
off: the answer has to come from the workbook. No index, database, GPU or large corpus is needed.

    python -m compare.harness.materialize sstqa_zh --n 3
    python -m compare emit sstqa_zh
    python -m compare run --tasks $COMPARE_WORK/tasks/sstqa_zh --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | source addresses, counts, and the two judge prompts that are quoted from ST-Raptor and from the ASTRA paper |
| `generator.py` | writes one instance (instructions, question, workbook, gold record) |
| `evaluator.py` | `evaluate()` for one answer and `aggregate()` for a run |
| `_astra_judge.py` | prompt builder and verdict parser for the ASTRA paper's prompt |
| `_official_sstqa_eval.py` | ST-Raptor's scoring rule (MIT License) |
| `run_policy.json` | network mode, instance counts, metric, the paired SOTA agent |
| `generator_summary.json` | packages the agent's container needs (`openpyxl`) |
| `benchmark_spec.json` | name and source addresses |
