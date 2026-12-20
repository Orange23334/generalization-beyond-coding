"""The answer judge described in the ASTRA paper, for SSTQA.

Origin of the prompt: Guo et al., "ASTRA: Adaptive Semantic Tree Reasoning Architecture"
(arXiv:2604.08999), appendix "Implementation of Evaluation Metrics": "we adopted an
LLM-as-a-Judge paradigm to assess answer accuracy, utilizing GPT-5 with a temperature of 0.3",
followed by the "Judge Prompt" box, which dataset_adapter.ASTRA_JUDGE_PROMPT quotes verbatim. The
prompt is quoted from the paper, not from the project's code; the code in this file is ours.

The verdict rule is the prompt's own contract (the reply is "Correct" or "Incorrect"), read
strictly: the first word of the reply decides. ASTRA's released code (evaluate.py::llm_judge)
tests `"correct" in result.lower()`, which is also true for "Incorrect"; that test is not
reproduced here. A reply that does not lead with either word is read only if it contains exactly
one of them; anything else is not a verdict, and the row is reported as ungraded.
"""
from __future__ import annotations

import re
from typing import Optional

from dataset_adapter import ASTRA_JUDGE_PROMPT

_LEADING = re.compile(r"^\W*(incorrect|correct)\b", re.IGNORECASE)
_INCORRECT = re.compile(r"\bincorrect\b", re.IGNORECASE)
_CORRECT = re.compile(r"\bcorrect\b", re.IGNORECASE)


def build_prompt(question: str, gold: str, prediction: str) -> str:
    """The paper's prompt with its three slots filled. Order and wording are the scorer."""
    return ASTRA_JUDGE_PROMPT.format(question=question, ground_truth=gold, prediction=prediction)


def verdict_of(judge_text: Optional[str]) -> tuple[Optional[bool], str]:
    """(verdict, how). verdict is None when the judge did not answer or answered off-contract."""
    if judge_text is None:
        return None, "no_reply"
    text = str(judge_text).strip()
    m = _LEADING.match(text)
    if m:
        return m.group(1).lower() == "correct", "leading_word"
    n_inc, n_cor = len(_INCORRECT.findall(text)), len(_CORRECT.findall(text))
    if n_inc and not n_cor:
        return False, "single_mention"
    if n_cor and not n_inc:
        return True, "single_mention"
    return None, "off_contract"
