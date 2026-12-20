"""Where SSTQA comes from, and what is fixed about it.

SSTQA is the benchmark introduced with ST-Raptor (arXiv:2508.18190): 764 questions over 102
real-world semi-structured tables with hierarchical headers and merged cells. It has an English
and a Chinese split with the same ids and the same table per id.

The English split is published in two places, and they are not the same release:

    huggingface.co/datasets/13515257315Tzr/SSTQA   test.jsonl + 102 workbooks   (complete)
    github.com/weAIDB/ST-Raptor  data/SSTQA-en/    test.jsonl + 100 workbooks   (3 and 6 missing)

Both carry the identical test.jsonl (sha256 8a3162846ee1e3fa...) and the 100 workbooks they share
are byte-identical, but the repository copy lacks table/3.xlsx and table/6.xlsx, which test.jsonl
references from 5 of its 764 questions (ids 21-25). The generator therefore raises on a missing
table instead of skipping the row.

The Chinese split (SSTQA-zh), which is the one this folder is used for in the paper, is
distributed in the repository of the ASTRA agent: github.com/zjukg/ASTRA at commit
b12d12a5e9fe011d46c2943adde75d96b3982d61, folder dataset/SSTQA-zh/ (test.jsonl with sha256
9b0dd99aa77a71c4..., and 102 workbooks). The generator reads whichever split SSTQA_SOURCE_ROOT
points at; the constants below are the same for both.

A row is {id, table_id, query, label} (the Chinese rows also carry type and difficulty). The table
is an .xlsx workbook, not a serialised grid, so the layout the question is about reaches the task
unchanged.
"""
from __future__ import annotations

SOURCE_URL = "https://huggingface.co/datasets/13515257315Tzr/SSTQA"      # complete: 102 workbooks
SOURCE_MIRROR = "https://github.com/weAIDB/ST-Raptor"                    # incomplete: 100 workbooks
LICENSE = "MIT (per the ST-Raptor repository)"

# The benchmark's own scorer: ai_evaluate.py's is_equal() formats this prompt and reads a bare T/F
# back; accuracy is the fraction of T.
SCORER_SOURCE = (
    "weAIDB/ST-Raptor ai_evaluate.py::is_equal + utils/prompt_template.py::evaluation_prompt_en, "
    "vendored verbatim as _official_sstqa_eval.py"
)

# Verbatim from utils/prompt_template.py::evaluation_prompt_en (ST-Raptor, MIT License). It must
# not be paraphrased or extended. The unit clause in its second line matters: 55.4% of the 764
# labels are bare numerals, and a judge without the clause marks a correct value wrong for
# carrying a unit the gold answer does not spell the same way.
# Origin: ST-Raptor, https://github.com/weAIDB/ST-Raptor (no commit pinned: taken from the default
# branch); MIT License, Copyright (c) 2025 ST-Raptor Project Authors (licenses/MIT-ST-Raptor.txt).
# Not modified.
OFFICIAL_JUDGE_PROMPT = """
### Instruction
You are given two values, A and B, and both are answers to the same question. A is the correct answer, and B is another person's answer. Determine whether B is correct based on A. Output T if B is correct, and F if it is incorrect.
If A and B are numerically equal but have different units (e.g., 498 vs. 498 billion yuan, 98 vs. 98 people), consider B correct.

### Input
A: {a}
B: {b}

### Note
Output T or F only. T indicates the answer is correct, and F indicates it is incorrect. Do not provide any explanation or additional formatting.
"""

# Quoted from the appendix "Implementation of Evaluation Metrics" of the ASTRA paper
# (arXiv:2604.08999), the box titled "Judge Prompt". The paper names GPT-5 at temperature 0.3 as
# the judge. Two things the paper does not settle: (1) ASTRA's released code
# (evaluate.py::llm_judge) uses a Chinese rendering of this prompt with one extra sentence
# ("semantically consistent counts as correct"), temperature 0 and a deepseek-v3 default; (2) gpt-5
# on an OpenAI-compatible endpoint accepts only its default temperature, so grading is sampled at
# the default. The prompt must not be paraphrased, and the unit clause of the benchmark's own
# prompt above must not be added to it: that is the other judge.
ASTRA_JUDGE_PROMPT = """Question: {question}

Correct Answer: {ground_truth}

Predicted Answer: {prediction}

Please judge whether the predicted answer is correct. If the answer involves numerical values, slight numerical errors are allowed. Please answer only "Correct" or "Incorrect"."""
ASTRA_JUDGE_SOURCE = (
    "zjukg/ASTRA, arXiv:2604.08999 appendix 'Implementation of Evaluation Metrics', Judge Prompt box, "
    "verbatim, GPT-5 judge; vendored as _astra_judge.py"
)

N_QUESTIONS = 764
N_TABLES = 102
SPLIT = "test"
