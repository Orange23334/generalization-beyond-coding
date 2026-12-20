"""Grader for the FrontierScience Research track: a rubric judge, at the benchmark's own success
threshold.

FrontierScience prescribes a rubric-driven LLM judge, but its release
(huggingface.co/datasets/openai/frontierscience) holds only the data and the rubrics. The judge
used here is the one of EoM, an earlier system evaluated on this track.

Third-party content in this file:
  RUBRIC_JUDGE_PROMPT is copied unchanged from EoM,
  https://github.com/zhentingqi/EoM, commit d608a2874340d08b5564cb16d558ffcefa5996a3,
  hayekmas/adapters/researchworld/prompts.py. `_parse_judge_response` is adapted (modified) from
  hayekmas/adapters/researchworld/env.py of the same commit. License of EoM: MIT, as stated in
  its README and pyproject.toml.

Two thresholds are reported, and they are different numbers.
  official -- FrontierScience counts a response as successful at >=7/10. This is the score.
  EoM      -- EoM's shipped configs/train_research.json sets `"judge": {"threshold": 0.5}`, so its
              reported accuracy counts a response as successful at >=5/10.
The judge call is the same in both cases (same prompt, same weighted total in [0, 1]); only the
cut differs, so both are computed from one judge call per instance. The fields named
`comparator_*` refer to EoM's protocol (its 19-task test split and its >=5/10 cut).

The judge model is `FRONTIERSCIENCE_JUDGE_MODEL`, else `JUDGE_MODEL`, else `gpt-5`, called through
the `openai` package with `OPENAI_API_KEY` and `OPENAI_BASE_URL`. `FRONTIERSCIENCE_JUDGE_EFFORT`
sets the reasoning effort of the call; the default is `high`, the judge setting of the paper and of
the benchmark's protocol; set it to an empty value to send no effort.

When the judge cannot be reached the verdict has stage=preflight. A rubric of open-ended
scientific criteria has no deterministic fallback, and a lenient substitute would replace the
benchmark's grader with a weaker one.
"""
from __future__ import annotations

import os
import re
from typing import Any, Iterable, Mapping, Optional

JUDGE_SOURCE = ("zhentingqi/EoM @main hayekmas/adapters/researchworld/prompts.py::RUBRIC_JUDGE_PROMPT "
                "and env.py::_parse_judge_response / score_answer_against_rubric")
OFFICIAL_THRESHOLD = 0.7      # FrontierScience: >=7/10 is a success
COMPARATOR_THRESHOLD = 0.5    # EoM configs/train_research.json judge.threshold
# FrontierAgent's benchmark harness pins openai/gpt-5 as the rubric judge; the coding agent and the
# purpose-built agent are both graded by it.
DEFAULT_JUDGE_MODEL = "gpt-5"
DEFAULT_JUDGE_EFFORT = "high"                    # GPT-5 at high effort: the paper's judge setting

# Copied unchanged from EoM's prompts.py (see the module docstring for the origin).
RUBRIC_JUDGE_PROMPT = """You are a strict and precise scientific-research evaluator.

You will be given:
1. A long-form scientific problem (possibly multi-part).
2. A rubric listing scoring items. Each item has a point value and an item description (often with sub-bullets, each worth a fraction of the main points).
3. A candidate solution submitted by a student.

Rubric:
<<<rubric>>>

Problem:
<<<problem>>>

Candidate solution:
<<<actual_output>>>

Instructions:
- Score EACH rubric item independently on a 0-1 scale (fraction of points awarded). Award credit only when the candidate solution actually contains the stated content (formula, derivation, or claim). Approximate matches with the correct physical meaning still count; cosmetic differences in notation are fine.
- Compute the weighted total = sum(points_i * fraction_i) / sum(points_i). This MUST be a number between 0 and 1.
- Be concise; do not repeat the rubric.

Respond with EXACTLY two lines:
SCORE: <weighted total between 0 and 1, rounded to 3 decimals>
REASON: <one sentence summarising which rubric items were satisfied vs missed>
"""

JUDGE_SYSTEM = (
    "You are a strict and precise scientific-research evaluator. "
    "Follow the exact output format requested in the user message."
)


def _parse_judge_response(response: str) -> tuple[float, str]:
    """Extract (score, reason) from the judge's text reply. Adapted from EoM's env.py."""
    score = 0.0
    reason = ""
    for line in (response or "").splitlines():
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith("SCORE:"):
            token = stripped.split(":", 1)[1].strip()
            try:
                score = float(token)
            except ValueError:
                score = 0.0
            score = max(0.0, min(1.0, score))
        elif upper.startswith("REASON"):
            reason = stripped[7:].strip().lstrip(":").strip()
    if not reason:
        reason = f"Score {score:.3f} (no reason parsed)."
    return score, reason


def _judge_disabled() -> bool:
    return os.environ.get("FRONTIERSCIENCE_EVALUATOR_MODE", "").strip().lower() == "preflight"


def _judge_model() -> str:
    # The name is passed to the endpoint as it is. An endpoint that serves the judge under another
    # name is addressed by setting FRONTIERSCIENCE_JUDGE_MODEL or JUDGE_MODEL to that name.
    return os.getenv("FRONTIERSCIENCE_JUDGE_MODEL") or os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL


def _call_judge(problem: str, rubric: str, answer: str) -> tuple[Optional[str], Optional[str]]:
    """Return (judge_text, error). The prompt is assembled by EoM's own .replace() chain.

    The call goes through the `openai` package, which is installable inside a Harbor verifier
    container, and reads the OPENAI_API_KEY / OPENAI_BASE_URL the verifier is given via
    `harbor run --ve`.
    """
    user_msg = (
        RUBRIC_JUDGE_PROMPT
        .replace("<<<rubric>>>", rubric)
        .replace("<<<problem>>>", problem)
        .replace("<<<actual_output>>>", answer)
    )
    model = _judge_model()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None, "missing dependency: OPENAI_API_KEY is not set"
    try:
        from openai import OpenAI
    except Exception as exc:  # noqa: BLE001
        return None, f"missing dependency: openai package unavailable ({exc})"
    kwargs = {"api_key": api_key}
    base = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
            or os.environ.get("OPENAI_BASE"))
    if base:
        kwargs["base_url"] = base
    try:
        # FRONTIERSCIENCE_JUDGE_EFFORT, default high: the benchmark's protocol is GPT-5 at high
        # effort (arXiv 2601.21165, section 2.3). An empty value sends no effort setting.
        _eff = os.environ.get("FRONTIERSCIENCE_JUDGE_EFFORT", DEFAULT_JUDGE_EFFORT)
        resp = OpenAI(**kwargs).chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": JUDGE_SYSTEM},
                      {"role": "user", "content": user_msg}],
            **({"reasoning_effort": _eff} if _eff else {}),
        )
        return resp.choices[0].message.content or "", None
    except Exception as exc:  # noqa: BLE001
        return None, f"judge_call_failed: {type(exc).__name__}: {exc}"


def _preflight(reason: str, extra: Mapping[str, Any]) -> dict[str, Any]:
    m = {"stage": "preflight", "judge_source": JUDGE_SOURCE, "preflight_reason": reason}
    m.update(extra)
    return {"correct": False, "score": 0.0, "metrics": m,
            "detail": f"preflight: the rubric judge could not run ({reason})"}


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}
    rubric = str(ir.get("rubric") or "")
    problem = str(ir.get("problem") or "")
    answer = next((str(fk[k]) for k in ("solution", "answer", "response", "final_answer")
                   if fk.get(k) is not None), "")
    carried = {
        "instance_index": instance_index,
        "subject": ir.get("subject"),
        "task_group_id": ir.get("task_group_id"),
        "in_comparator_test_split": bool(ir.get("in_comparator_test_split")),
        "comparator_trained_on": bool(ir.get("comparator_trained_on")),
        "is_duplicate_row": bool(ir.get("is_duplicate_row")),
        "answer_chars": len(answer),
    }
    if not rubric or not problem:
        return _preflight("instance_result carries no rubric or no problem", carried)

    if not answer.strip():
        # An empty submission needs no judge call: every rubric item requires stated content.
        return {"correct": False, "score": 0.0,
                "metrics": {"pattern": "eom-rubric-judge", "judge_source": JUDGE_SOURCE,
                            "rubric_score": 0.0, "points_out_of_10": 0.0,
                            "official_success": False, "comparator_success": False,
                            "judge_called": False, "judge_reason": "empty submission",
                            **carried},
                "detail": "empty submission scores 0/10 without a judge call"}

    if _judge_disabled():
        return _preflight("FRONTIERSCIENCE_EVALUATOR_MODE=preflight", carried)

    text, err = _call_judge(problem, rubric, answer)
    if err is not None:
        return _preflight(err, carried)
    score, reason = _parse_judge_response(text or "")
    if not re.search(r"^\s*SCORE\s*:", text or "", re.I | re.M):
        return _preflight("judge emitted no SCORE: line", {**carried, "judge_raw": (text or "")[:400]})
    return {"correct": bool(score >= OFFICIAL_THRESHOLD),
            "score": 1.0 if score >= OFFICIAL_THRESHOLD else 0.0,
            "metrics": {"pattern": "eom-rubric-judge", "judge_source": JUDGE_SOURCE,
                        "judge_model": _judge_model(), "judge_called": True,
                        "judge_reasoning_effort": os.environ.get("FRONTIERSCIENCE_JUDGE_EFFORT", DEFAULT_JUDGE_EFFORT) or "default",
                        "rubric_score": round(score, 4),
                        "points_out_of_10": round(score * 10.0, 3),
                        "official_success": bool(score >= OFFICIAL_THRESHOLD),
                        "comparator_success": bool(score >= COMPARATOR_THRESHOLD),
                        "judge_reason": reason[:300], **carried},
            "detail": f"rubric score {score:.3f} ({score*10:.2f}/10); "
                      f"official >=7/10 {'pass' if score >= OFFICIAL_THRESHOLD else 'fail'}, "
                      f"comparator >=5/10 {'pass' if score >= COMPARATOR_THRESHOLD else 'fail'}"}


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    scored = [r for r in rows if r["metrics"].get("stage") != "preflight"]
    pre = len(rows) - len(scored)
    if not scored:
        return {"correct": False, "score": 0.0,
                "metrics": {"stage": "preflight", "judge_source": JUDGE_SOURCE,
                            "n_preflight": pre, "n": len(rows)},
                "detail": f"all {len(rows)} instances are preflight: the rubric judge did not run"}

    def rate(sub, key):
        return 100.0 * sum(1 for r in sub if r["metrics"].get(key)) / len(sub) if sub else None

    uniq = [r for r in scored if not r["metrics"].get("is_duplicate_row")]
    cmp_rows = [r for r in scored if r["metrics"].get("in_comparator_test_split")]
    official = rate(scored, "official_success")
    by_subject = {}
    for s in ("physics", "chemistry", "biology"):
        sub = [r for r in scored if r["metrics"].get("subject") == s]
        if sub:
            by_subject[s] = round(rate(sub, "official_success"), 4)
    mean_pts = sum(r["metrics"].get("points_out_of_10") or 0.0 for r in scored) / len(scored)
    return {"correct": False, "score": round(official, 4),
            "metrics": {
                "official_metric": "rubric_success_rate_at_7_of_10",
                "judge_source": JUDGE_SOURCE,
                "official_success_rate": round(official, 4),
                "n": len(scored), "n_preflight": pre,
                "official_success_rate_deduplicated": round(rate(uniq, "official_success"), 4),
                "n_deduplicated": len(uniq),
                # The number comparable to EoM's published score: its own 19-task test split at
                # its own >=5/10 cut. It is not comparable to official_success_rate.
                "comparator_protocol_accuracy": round(rate(cmp_rows, "comparator_success"), 4) if cmp_rows else None,
                "n_comparator_split": len(cmp_rows),
                "comparator_threshold_on_full_set": round(rate(scored, "comparator_success"), 4),
                "mean_points_out_of_10": round(mean_pts, 4),
                "by_subject_official": by_subject,
                "n_judge_called": sum(1 for r in scored if r["metrics"].get("judge_called")),
            },
            "detail": (f"official success rate {official:.2f} at >=7/10 over {len(scored)} "
                       f"(mean {mean_pts:.2f}/10); comparator protocol "
                       f"{rate(cmp_rows,'comparator_success') if cmp_rows else float('nan'):.2f} "
                       f"on its {len(cmp_rows)}-task split at >=5/10")}
