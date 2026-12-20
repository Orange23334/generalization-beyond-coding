"""The deterministic stand-in for Earth-Bench's answer-extraction step.

score.py reports it as its third column ("regex") beside the extraction step's output and the raw
answer, so that the contribution of the extraction model is a number.
"""
from __future__ import annotations

import re

_TAGGED = re.compile(r"<Answer>\s*([A-F])(?=\s*[.):\-]|\s*<)", re.IGNORECASE)


def normalise(text: str) -> str:
    """The deterministic part of the official pipeline's GPT-4o polish step.

    Earth-Agent's system prompt asks for `<Answer>Your choice<Answer>`, and the model often writes
    the choice in full ("<Answer>C. Decreasing dryness ...<Answer>"). Upstream then runs
    process/polish_answer.py, a per-question GPT-4o rewrite into `<Answer>X<Answer>`, before the
    extractor. When the text inside the tags starts with a single option letter followed by a
    separator, the letter is what the polish would have produced, so it is rewritten to
    `<Answer>X<Answer>` and the official extractor's branch 2 fires. Anything else is passed through
    untouched and lands in the extractor's later branches, exactly as a coding-agent answer of the
    same shape would.
    """
    m = _TAGGED.search(text or "")
    return f"<Answer>{m.group(1).upper()}<Answer>" if m else (text or "")
