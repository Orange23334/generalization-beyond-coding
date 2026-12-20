# Origin: ST-Raptor (the project that introduced SSTQA), https://github.com/weAIDB/ST-Raptor
# Files reproduced: ai_evaluate.py (functions is_equal and evaluate) and, in dataset_adapter.py,
#   utils/prompt_template.py::evaluation_prompt_en.
# Commit: not pinned; the scoring rule was taken from the repository's default branch.
# License: MIT (as stated in the ST-Raptor repository).
# Modified: the two upstream functions are re-expressed as the three functions below; the scoring
#   rule (`"T" in judge`) and the prompt are unchanged.
"""SSTQA's own grading, reproduced from ST-Raptor.

Upstream is two functions:

    ai_evaluate.py::is_equal(a, b)      formats evaluation_prompt_en, calls the model, returns text
    ai_evaluate.py::evaluate(...)       counts a row correct when "T" in row["judge"]

Both are reproduced here exactly, including the `"T" in judge` test instead of a stricter
`judge.strip() == "T"`. The loose test is what produced every published SSTQA accuracy, so
tightening it would grade on a scale nobody else used. Its consequence is recorded in
`verdict_of`: a judge that answers "F" is incorrect, but a judge that answers "The answer is T"
is correct, and so is one that answers "True". The raw judge text is recorded in every verdict so
this can be audited.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from dataset_adapter import OFFICIAL_JUDGE_PROMPT


def build_prompt(gold: str, prediction: str) -> str:
    """ai_evaluate.py::is_equal line 1, verbatim: evaluation_prompt.format(a=a, b=b).

    Upstream passes (label, model_output) in that order, so A is the gold answer and B is the
    prediction. Reversing them changes the question the judge is asked (the prompt says "A is
    the correct answer"), so the order is part of the scorer.
    """
    return OFFICIAL_JUDGE_PROMPT.format(a=gold, b=prediction)


def verdict_of(judge_text: Optional[str]) -> Optional[bool]:
    """ai_evaluate.py::evaluate, verbatim: `if "T" in row["judge"]`.

    Returns None when there is no judge text at all. None is not False: upstream `continue`s past
    a row whose judge call raised, dropping it from both numerator and denominator, and a
    verdict of None here lets the caller do the same instead of scoring a failed judge call as a
    wrong answer.
    """
    if judge_text is None:
        return None
    return "T" in str(judge_text)


def normalise_prediction(prediction: Any) -> str:
    """What upstream passes as B.

    ai_evaluate.py passes row["model_output"] through untouched for every system except one, where
    it strips a four-character suffix (`[:-4]`) for `tablellama` specifically. That branch is a
    fix for one baseline's output format, not part of the metric, so it is not reproduced.
    """
    if prediction is None:
        return ""
    return prediction if isinstance(prediction, str) else str(prediction)
