"""Grader for the CRAG KG-answerable public-test set: the official scorer, repaired and called.

Why the official scorer is called and not reimplemented
-------------------------------------------------------
CRAG's official grader is facebookresearch/CRAG @ ad15188 local_evaluation.py, driving the judge
prompt in prompts/templates.py from the same commit. This file expects both beside it, as
_official_scorer.py (local_evaluation.py with the repairs listed in the README of this folder)
and _official_templates.py (identical to upstream), and `evaluate()` below calls
`_official_scorer.evaluate_predictions` with a one-item batch. The categories, the exact-match
short circuit, both "invalid" rules, the missing rule, the 75-token Llama-2 trim, the judge
prompt and the aggregate formula are upstream's.

The official file does not execute as published: it has six defects, each repaired by the
smallest edit that makes the line run. No scoring rule is changed.

CacheRAG's own scorer is not used
---------------------------------
CacheRAG's paper says it "adopted the auto-evaluation scheme used in CRAG". Its released scorer,
scripts/crag-cacherag-deepseek-eval.py line 161, short-circuits an item to correct whenever the
ground-truth string is a substring of the answer:

    if (str(cur_answer).lower() in llm_answer) or (str(cur_answer).split("(")[0].strip().lower()
        in llm_answer) or (str(cur_answer).lower() in llm_answer.replace('_', " ")):

Over its own 578 released answers that rule fires on 321/578 = 55.5% and marks them correct
without calling a judge, while the official rule (full string equality, local_evaluation.py
L231) fires on 0/578. Gold "1" is matched inside the score string "1 - 2" on an answer whose
stated final is 2; gold "0" is matched inside "2024" on an answer that says "I don't know". None
of that exists in the official scorer, so none of it is here.

The metric
----------
Truthfulness, the metric the KDD Cup awarded on. Upstream computes it at local_evaluation.py L261
as `(2 * n_correct + n_miss) / n - 1`, which is identically accuracy - hallucination for per-item
scores of 1 / 0 / -1. `aggregate()` returns exactly that expression as its headline `score`, and
reports accuracy, hallucination and missing beside it.

Per-instance `score` is accuracy (1.0 or 0.0), not truthfulness: truthfulness is signed and Harbor
reads the per-instance number as a reward. The signed per-item value is carried in
`metrics.truthfulness` and is what `aggregate()` sums.

The judge
---------
The official specification is two evaluators averaged, "ChatGPT (gpt-3.5-turbo-0125) and Llama 3
(llama-3-70B-instruct)". Neither can be run: gpt-3.5-turbo-0125 is retired, and the llama branch
of the official scorer was never written (upstream L275 raises NotImplementedError). A
substitution is unavoidable and is declared: the default judge is claude-sonnet-4.5, a model from
a different family than the systems it grades. Override it with CRAG_EVAL_MODEL or JUDGE_MODEL.
The judge is called through the `openai` package with OPENAI_API_KEY and OPENAI_BASE_URL. The
model that graded each item is recorded on that item.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

try:                       # declared so the task image installs it and the verifier is networked
    import openai          # noqa: F401
except Exception:          # pragma: no cover
    openai = None

try:                       # the official 75-token Llama-2 trim needs this
    import tokenizers      # noqa: F401
except Exception:          # pragma: no cover
    tokenizers = None


_OFFICIAL = None


def _load_official():
    """_official_scorer.py, beside this file. Loaded by path so the module name cannot collide.

    Memoised: the module holds the process-wide state that keeps the grader cheap and stable --
    the loaded Llama-2 tokenizer and whether this endpoint accepts `response_format` -- and
    re-executing it per instance would rediscover both every time.
    """
    global _OFFICIAL
    if _OFFICIAL is not None:
        return _OFFICIAL
    path = Path(__file__).resolve().parent / "_official_scorer.py"
    spec = importlib.util.spec_from_file_location("_crag_official_scorer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the vendored official scorer from {path}")
    import sys
    sys.path.insert(0, str(path.parent))       # _official_templates.py imports by name
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _OFFICIAL = mod
    return mod


SCORER_SOURCE = (
    "facebookresearch/CRAG @ad1518887dd4d9ebcd7de95388c7a62751e7705c local_evaluation.py"
    "::evaluate_predictions + prompts/templates.py (vendored verbatim as _official_templates.py, "
    "sha256 adf6eb07eb08b8bae9cebe76465db4857eedf4855f29efb9b43bacf03eff2fcf); six documented "
    "repairs in _official_scorer.py make the file executable and change no scoring rule"
)
# One judge grades the coding agent and the purpose-built agent, and it is never from the model
# family of a system it grades. CRAG's stated judges cannot be run (gpt-3.5-turbo-0125 is retired,
# llama-3-70B was never implemented upstream) and both graded systems run on gpt-5.6, so the
# judge is claude-sonnet-4.5.
DEFAULT_JUDGE = "claude-sonnet-4.5"
ANSWER_KEYS = ("answer", "final_answer", "prediction", "response")


def _judge_model() -> str:
    # The name is passed to the endpoint as it is. An endpoint that serves the judge under another
    # name is addressed by setting CRAG_EVAL_MODEL or JUDGE_MODEL to that name.
    return os.environ.get("CRAG_EVAL_MODEL") or os.environ.get("JUDGE_MODEL") or DEFAULT_JUDGE


def _client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set, so the official judge cannot be called")
    kwargs: dict[str, Any] = {"api_key": key}
    base = os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
    if base:
        kwargs["base_url"] = base
    return OpenAI(**kwargs)


def _prediction(final_kwargs) -> str:
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}
    for k in ANSWER_KEYS:
        v = fk.get(k)
        if v is not None and str(v).strip():
            return str(v)
    return ""


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result or {}
    question = ir.get("question") or ""
    gts = ir.get("ground_truths") or [ir.get("ground_truth") or ir.get("answer") or ""]
    prediction = _prediction(final_kwargs)
    model = _judge_model()

    base = {
        "pattern": "crag-official-truthfulness",
        "scorer_source": SCORER_SOURCE,
        "judge_model": model,
        "interaction_id": ir.get("interaction_id"),
        "subset": ir.get("subset"),
        "domain": ir.get("domain"),
        "ground_truth": ir.get("ground_truth"),
        "n_ground_truths": len(gts),
        "raw_prediction": prediction[:400],
        "prediction_empty": not prediction.strip(),
        "instance_index": instance_index,
    }

    if not prediction.strip():
        # An empty answer is `missing`, and it must not reach the judge.
        # Upstream's missing rule is a substring test for "i don't know" (local_evaluation.py
        # L215). A submission in the competition always carried text, so upstream never had to
        # decide what an empty answer is: it matches neither the missing rule nor either invalid
        # rule, falls through to the LLM judge, and the judge is free to hallucinate: an agent
        # that does nothing and submits {} can be routed to the judge and come back `correct`, a
        # reward of 1.0 for answering nothing.
        # This adds no scoring rule: "no answer was given" is `missing` in CRAG's taxonomy
        # (accuracy 0, truthfulness 0), which is what upstream's own "I don't know" branch
        # assigns. The classification is made here and not in _official_scorer.py, so that the
        # copied file stays what it claims to be.
        return {
            "correct": False,
            "score": 0.0,
            "metrics": dict(base, category="missing", route="empty_prediction",
                            judged=False, truthfulness=0, is_correct=False, is_missing=True,
                            is_hallucination=False, trim_applied=False,
                            empty_prediction_shortcircuit=True),
            "detail": ("official CRAG auto-eval -> missing (route=empty_prediction, no judge "
                       "call); per-item truthfulness +0"),
        }

    try:
        official = _load_official()
        client = _client()
        res = official.evaluate_predictions([question], [gts], [prediction], model, client)
        item = res["per_item"][0]
        backend = official.tokenizer_backend()
    except Exception as exc:
        # A grader that could not run is not a wrong answer. The record says so: aggregate()
        # counts these, keeps them out of the denominator, and does not present a headline as if
        # they had been graded. `JudgeUnavailable` is the repaired scorer's signal that the judge
        # did not answer for this item; upstream would have counted it incorrect.
        reason = "judge_unavailable" if type(exc).__name__ == "JudgeUnavailable" else "grader_error"
        base.update({"stage": "preflight", "preflight_reason": reason,
                     "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                     "category": None, "truthfulness": None})
        return {"correct": False, "score": 0.0, "metrics": base,
                "detail": f"GRADER DID NOT RUN ({reason}): {type(exc).__name__}: {str(exc)[:200]}"}

    category = item["category"]
    truthfulness = float(res["score"])              # (2*n_correct + n_miss)/1 - 1  -> 1 / 0 / -1
    accuracy = float(res["accuracy"])               # 1.0 or 0.0
    base.update({
        "stage": "scored",
        "category": category,                       # correct | missing | hallucination
        "route": item["route"],                     # which upstream branch decided it
        "judged": bool(item["judged"]),
        "truthfulness": truthfulness,
        "accuracy": accuracy,
        "is_correct": category == "correct",
        "is_missing": category == "missing",
        "is_hallucination": category == "hallucination",
        "trim_backend": backend,                    # llama2_pinned is the official trim
        "trim_applied": item["trimmed_prediction"].strip().lower() != prediction.strip().lower(),
        "trimmed_prediction": item["trimmed_prediction"][:400],
    })
    return {
        "correct": category == "correct",
        "score": accuracy,
        "metrics": base,
        "detail": (f"official CRAG auto-eval -> {category} (route={item['route']}, "
                   f"judge={model}); per-item truthfulness {truthfulness:+.0f}"),
    }


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    mets = [r["metrics"] for r in rows]
    scored = [m for m in mets if m.get("stage") == "scored"]
    pre = [m for m in mets if m.get("stage") != "scored"]
    n = len(scored)
    if n == 0:
        return {"correct": False, "score": 0.0,
                "metrics": {"official_metric": "truthfulness", "scorer_source": SCORER_SOURCE,
                            "n": 0, "n_preflight": len(pre)},
                "detail": "no instance was graded; every record is a grader preflight failure"}

    n_correct = sum(1 for m in scored if m.get("is_correct"))
    n_miss = sum(1 for m in scored if m.get("is_missing"))
    n_hall = n - n_correct - n_miss
    # local_evaluation.py L261, verbatim. Identically accuracy - hallucination.
    truthfulness = (2 * n_correct + n_miss) / n - 1

    def by(key):
        out = {}
        for v in sorted({m.get(key) for m in scored if m.get(key)}):
            g = [m for m in scored if m.get(key) == v]
            c = sum(1 for m in g if m.get("is_correct"))
            k = sum(1 for m in g if m.get("is_missing"))
            out[v] = {"n": len(g), "accuracy": round(c / len(g), 4),
                      "hallucination": round((len(g) - c - k) / len(g), 4),
                      "missing": round(k / len(g), 4),
                      "truthfulness": round((2 * c + k) / len(g) - 1, 4)}
        return out

    n_proxy = sum(1 for m in scored if m.get("trim_backend") != "llama2_pinned")
    return {
        "correct": False,
        # The headline is truthfulness, the metric CacheRAG reports and the KDD Cup awarded on.
        # Accuracy is reported beside it and never in place of it.
        "score": round(truthfulness, 4),
        "metrics": {
            "official_metric": "truthfulness",
            "official_metric_formula": "(2*n_correct + n_miss)/n - 1  ==  accuracy - hallucination",
            "scorer_source": SCORER_SOURCE,
            "judge_model": scored[0].get("judge_model"),
            "truthfulness": round(truthfulness, 4),
            "accuracy": round(n_correct / n, 4),
            "hallucination": round(n_hall / n, 4),
            "missing": round(n_miss / n, 4),
            "n": n,
            "n_correct": n_correct,
            "n_hallucination": n_hall,
            "n_miss": n_miss,
            "by_subset": by("subset"),
            "by_domain": by("domain"),
            "n_judged": sum(1 for m in scored if m.get("judged")),
            "n_exact_match": sum(1 for m in scored if m.get("route") == "exact_match"),
            "n_empty_prediction": sum(1 for m in scored if m.get("prediction_empty")),
            "n_trim_applied": sum(1 for m in scored if m.get("trim_applied")),
            # A run where the pinned Llama-2 tokenizer could not be fetched did not apply the
            # official trim, and its number is not comparable to one that did. 200 of CacheRAG's
            # own 578 released answers exceed 75 Llama-2 tokens, so this is not a rounding
            # difference.
            "n_proxy_trim": n_proxy,
            "n_preflight": len(pre),
            "n_judge_unavailable": sum(1 for m in pre
                                       if m.get("preflight_reason") == "judge_unavailable"),
        },
        "detail": (f"truthfulness {truthfulness:.4f} over {n} graded "
                   f"(accuracy {n_correct / n:.4f}, hallucination {n_hall / n:.4f}, "
                   f"missing {n_miss / n:.4f})"
                   + (f"; {len(pre)} instance(s) NOT graded" if pre else "")
                   + (f"; {n_proxy} used the proxy trim, not the official one" if n_proxy else "")),
    }
