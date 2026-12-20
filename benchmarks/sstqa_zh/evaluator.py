"""Score one SSTQA answer with a judge model.

Headline metric: `accuracy`, the fraction of the questions the judge marks correct.

Three judge prompts are available, selected with SSTQA_JUDGE_PROMPT:

  * astra_released_zh : the Chinese judge prompt of ASTRA's released code (_astra_judge_zh.py).
                        This is the prompt of the paper's SSTQA (zh) row, with gpt-5 as the judge
                        model; both agents are graded with it. It is the default of this file.
  * astra_paper       : the English "Judge Prompt" box of the ASTRA paper (arXiv:2604.08999,
                        appendix "Implementation of Evaluation Metrics"), in _astra_judge.py.
  * benchmark         : the benchmark's own prompt from ST-Raptor's ai_evaluate.py (A/B, T/F, with
                        a unit-tolerance clause), in _official_sstqa_eval.py.

The prompts are lenient on different axes (ASTRA's tolerate rounding and see the question;
ST-Raptor's tolerates a missing unit), and 423 of the 764 labels are bare numerals, so the choice
moves the number. aggregate() refuses to report a single headline for a run that mixes prompts or
judge models, and every verdict records the prompt id and the model used.

The default judge model is gpt-5, the model the ASTRA paper names; SSTQA_JUDGE_MODEL or JUDGE_MODEL
overrides it with the name the endpoint uses.

What cannot be matched: (1) the ASTRA paper says temperature 0.3, but gpt-5 on an
OpenAI-compatible endpoint accepts only its default temperature, so grading is sampled at the
default and can move when the same answers are graded again; (2) ASTRA released no per-item
outputs, so its published score cannot be re-graded: the like-for-like number is a run of ASTRA
graded here.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

sys.path.insert(0, str(Path(__file__).parent))

import _astra_judge as astra                     # noqa: E402
import _official_sstqa_eval as official          # noqa: E402
import _astra_judge_zh as astra_zh               # noqa: E402
from dataset_adapter import ASTRA_JUDGE_SOURCE, SCORER_SOURCE, SOURCE_URL   # noqa: E402

OFFICIAL_METRIC = "accuracy"
DEFAULT_JUDGE_MODEL = "gpt-5"                    # ASTRA's judge model (paper appendix)
JUDGE_ENV = "SSTQA_JUDGE_MODEL"
JUDGE_PROMPT_ENV = "SSTQA_JUDGE_PROMPT"
JUDGE_PROMPTS = {"astra_paper": ASTRA_JUDGE_SOURCE, "benchmark": SCORER_SOURCE,
                 # The judge of the Chinese split: both agents are graded with the Chinese
                 # prompt of ASTRA's released code. Under the other two prompts a Chinese reply
                 # of the judge is off-contract and the row is ungraded.
                 "astra_released_zh": astra_zh.JUDGE_PROMPT_SOURCE}
DEFAULT_JUDGE_PROMPT = "astra_released_zh"      # the judge prompt of the paper's row
ANSWER_KEYS = ("answer", "final_answer", "prediction", "response", "result")


def _resolve_model(name: str) -> str:
    """The judge model name as the endpoint knows it.

    The name is passed through unchanged. An endpoint that serves the judge under another name
    is handled by setting SSTQA_JUDGE_MODEL (or JUDGE_MODEL) to that name.
    """
    return name


def _judge_model() -> str:
    return _resolve_model(os.environ.get(JUDGE_ENV) or os.environ.get("JUDGE_MODEL")
                          or DEFAULT_JUDGE_MODEL)


def _judge_prompt_id() -> str:
    v = (os.environ.get(JUDGE_PROMPT_ENV) or DEFAULT_JUDGE_PROMPT).strip()
    if v not in JUDGE_PROMPTS:
        raise ValueError(f"{JUDGE_PROMPT_ENV}={v!r}; expected one of {sorted(JUDGE_PROMPTS)}")
    return v


def _call_judge(prompt: str) -> tuple[Optional[str], Optional[str]]:
    """(judge_text, error). Never raises: a judge that cannot be reached is not a wrong answer.

    Upstream `continue`s past a row whose judge call raised, dropping it from the denominator.
    Reproducing that means the caller has to be able to tell "judge said F" from "judge never
    answered", so the error travels back instead of being flattened into a 0.0.
    """
    try:
        from openai import OpenAI
    except Exception as exc:                       # noqa: BLE001
        return None, f"openai package unavailable: {exc}"
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None, "OPENAI_API_KEY is unset; the judge cannot be reached"
    try:
        client = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
        # No temperature is sent. ASTRA's paper says 0.3; gpt-5 answers "Unsupported value:
        # 'temperature' does not support 0.3 with this model. Only the default (1) value is
        # supported". Asking and retrying on refusal would pay for two calls on every row, so
        # the parameter is left out.
        #
        # The consequence: grading is sampled, not deterministic, so grading the same answers
        # again can move the score. Set SSTQA_JUDGE_TEMPERATURE to send a temperature explicitly
        # if the judge model accepts one.
        kw = {"model": _judge_model(), "messages": [{"role": "user", "content": prompt}]}
        t = os.environ.get("SSTQA_JUDGE_TEMPERATURE")
        if t:
            kw["temperature"] = float(t)
        resp = client.chat.completions.create(**kw)
        return (resp.choices[0].message.content or ""), None
    except Exception as exc:                       # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}

    raw, used_key = None, None
    for k in ANSWER_KEYS:
        if fk.get(k) is not None:
            raw, used_key = fk[k], k
            break

    gold = str(ir.get("label") or "")
    question = str(ir.get("query") or "")
    qid = ir.get("id", instance_index)
    prompt_id = _judge_prompt_id()
    base = {
        "pattern": ("sstqa-astra-judge" if prompt_id == "astra_paper"
                    else "sstqa-astra-judge-zh" if prompt_id == "astra_released_zh"
                    else "sstqa-official-llm-judge"),
        "scorer_source": JUDGE_PROMPTS[prompt_id],
        "source_url": SOURCE_URL,
        "headline_metric": OFFICIAL_METRIC,
        "sstqa_id": qid,
        "table_id": ir.get("table_id"),
        "judge_model": _judge_model(),
        "judge_prompt": prompt_id,
        "answer_key_used": used_key,
        "answer_missing": raw is None,
    }

    if raw is None:
        # No answer at all is a wrong answer, not an ungradeable row: the agent had its turn.
        return {"correct": False, "score": 0.0,
                "metrics": {**base, "accuracy": 0, "judge_called": False},
                "detail": f"sstqa id={qid} accuracy=0 (no answer submitted)"}

    prediction = official.normalise_prediction(raw)
    if prompt_id == "astra_released_zh":
        # Same contract as the astra_paper branch: the released Chinese prompt needs the question,
        # so a gold row without one cannot be graded on this scale and is not silently moved to
        # another. base already carries judge_prompt, so the row says which scale refused it.
        if not question:
            # Ungraded, not zero, by the same rule as the astra_paper branch below. A row the scale
            # cannot grade must leave the denominator, or a missing question becomes a wrong answer.
            return {"correct": False, "score": 0.0,
                    "metrics": {**base, "accuracy": None, "judge_called": False,
                                "judge_error": "instance_result carries no `query`; ASTRA's released "
                                               "Chinese prompt takes the question."},
                    "detail": f"sstqa id={qid} UNGRADED (no question in instance_result)"}
        prompt = astra_zh.build_prompt(question, gold, prediction)
        judge_text, err = _call_judge(prompt)
        verdict, parse = astra_zh.verdict_of(judge_text)
        # Counted, never used to score: what ASTRA's own substring line would have said. "正确" is a
        # substring of "不正确", so upstream records a "不正确" verdict as correct; the gap between
        # the two rules is reported instead of inherited.
        base = {**base, "released_rule_verdict": astra_zh.released_rule(judge_text),
                "released_rule_would_differ": (astra_zh.released_rule(judge_text) is not None
                                               and verdict is not None
                                               and astra_zh.released_rule(judge_text) != verdict)}
    elif prompt_id == "astra_paper":
        if not question:
            # The gold record carries no question (it was materialized by a generator that did
            # not write one). Grading with the other prompt instead would put this row on a
            # different scale from its neighbours.
            return {"correct": False, "score": 0.0,
                    "metrics": {**base, "accuracy": None, "judge_called": False,
                                "judge_error": "instance_result carries no `query`; ASTRA's prompt "
                                               "takes the question. Re-materialize from the "
                                               "generator that writes it."},
                    "detail": f"sstqa id={qid} UNGRADED (no question in instance_result)"}
        prompt = astra.build_prompt(question, gold, prediction)
        judge_text, err = _call_judge(prompt)
        verdict, parse = astra.verdict_of(judge_text)
    else:
        prompt = official.build_prompt(gold, prediction)
        judge_text, err = _call_judge(prompt)
        verdict, parse = official.verdict_of(judge_text), "contains_T"

    if verdict is None:
        # Upstream drops these from the denominator. Signal that with accuracy=None so aggregate()
        # can exclude the row rather than averaging a fabricated zero into the headline.
        why = err or f"off-contract reply {str(judge_text)[:80]!r}"
        return {"correct": False, "score": 0.0,
                "metrics": {**base, "accuracy": None, "judge_called": True, "judge_parse": parse,
                            "judge_error": why, "judge_raw": judge_text},
                "detail": f"sstqa id={qid} UNGRADED ({why})"}

    return {"correct": bool(verdict), "score": 1.0 if verdict else 0.0,
            "metrics": {**base, "accuracy": int(bool(verdict)), "judge_called": True,
                        "judge_parse": parse, "judge_raw": judge_text,
                        "prediction_chars": len(prediction)},
            "detail": (f"sstqa id={qid} accuracy={int(bool(verdict))} judge={_judge_model()} "
                       f"prompt={prompt_id}")}


def _mean(vals: Iterable[Any]) -> Optional[float]:
    v = [x for x in vals if isinstance(x, (int, float))]
    return round(sum(v) / len(v), 4) if v else None


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r["metrics"] for r in verdicts
            if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    if not rows:
        return {"headline_metric": OFFICIAL_METRIC, "n": 0}

    graded = [r for r in rows if isinstance(r.get("accuracy"), int)]
    ungraded = [r for r in rows if r.get("accuracy") is None]

    judges = sorted({str(r.get("judge_model")) for r in rows if r.get("judge_model")})
    prompts = sorted({str(r.get("judge_prompt") or "benchmark") for r in rows})
    by_table: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in graded:
        by_table[str(r.get("table_id"))].append(r)

    out: dict[str, Any] = {
        "headline_metric": OFFICIAL_METRIC,
        "scorer_source": JUDGE_PROMPTS.get(prompts[0], SCORER_SOURCE) if len(prompts) == 1 else "MIXED",
        "judge_prompts_used": prompts,
        "n": len(rows),
        "n_graded": len(graded),
        "n_ungraded": len(ungraded),
        "accuracy": _mean([r.get("accuracy") for r in graded]),
        "judge_models_used": judges,
        "n_tables": len(by_table),
    }
    # Upstream's denominator is the rows it managed to grade. The note says so when the two
    # differ: an accuracy over 700 of 764 rows is not the same measurement as one over all 764.
    if ungraded:
        out["denominator_note"] = (
            f"{len(ungraded)} of {len(rows)} rows could not be graded because the judge did not "
            f"answer, and are excluded from `accuracy` -- which is what ai_evaluate.py does. "
            f"An accuracy over {len(graded)} rows is not comparable to a published one over 764 "
            f"without saying so.")
    if len(prompts) > 1:
        out["judge_prompt_mismatch"] = (
            f"Rows in this run were graded with MORE THAN ONE judge prompt ({prompts}). The two "
            f"prompts are lenient on different axes and the headline is not on a single scale; "
            f"regrade the run under one SSTQA_JUDGE_PROMPT before reporting it.")
    if len(judges) > 1:
        out["judge_mismatch"] = (
            f"Rows in this run were graded by MORE THAN ONE judge model ({judges}). The headline "
            f"is not on a single scale and must not be reported until the run is regraded.")
    return out
