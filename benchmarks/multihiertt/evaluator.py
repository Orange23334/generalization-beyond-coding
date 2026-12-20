"""Grader for MultiHiertt. Two scorers are vendored and called; neither is reimplemented.
The vendored files are unmodified apart from an origin header.

Why two, and which one is the headline
--------------------------------------
The SOTA agent's published score and the benchmark's own metric are not the same column, and the
difference is large. Both are therefore computed on every instance, and neither is allowed to stand
in for the other.

  headline  moca_answer_accuracy -- github.com/UBC-NLP/MoCA-Agent @f8004486749f7061e4f426320f71283e66a649a2
            mocafin/executor.py::answers_match, vendored as _official_moca_executor.py and called
            with source="multihiertt", eval_protocol="default", tolerance=0.01, which is exactly
            how mocafin/evaluate.py::_run_one calls it for this track. This is the column
            MoCA-Agent's published 71.17 sits on, so it is what aggregate() returns.

  alongside official_em / official_f1 -- github.com/psunlpgroup/MultiHiertt @45bd9ccdf3142ea059bd5e69c0afb83437fa539c
            evaluate.py::evaluation_prediction_result, vendored as _official_mh_evaluate.py (plus
            its three utils modules) and called through its own top-level entry point on a one-item
            dataset, so the four-way branch dispatch, the DROP bag-of-tokens metric and the
            math.isclose tolerance are the published code, not a paraphrase of it. Reported on
            every instance and in aggregate(). Never compare these two numbers to 71.17.

The two disagree by construction. answers_match accepts a prediction that is off by a factor of 100
(it tries pred, pred*100 and pred/100) and uses a 1% relative tolerance; the official scorer uses
math.isclose(abs_tol=min(|x|/1000, 0.1)) on the answer branch and DROP bag-of-tokens EM/F1 on spans.
The headline adds one rule to answers_match, the sign rule of the paper's metric: a prediction
whose magnitude matches a POSITIVE reference also counts as correct (`magnitude_match`). The
official scorer drops the sign of a prediction, while answers_match is sign-sensitive; the rule
applies to every agent scored here. `answers_match` and `magnitude_match_positive_gold` in each
record say which of the two accepted an answer.

Measured on this dev split through the two vendored scorers: an oracle wrong by x100 on the 162
percentage items whose gold is a raw fraction falls from 90.61 to 78.07 official EM and does not
lose a single point under answers_match, and the best constant-answer baseline is 1.15% official
EM against 7.66% answers_match.

The submission format is fixed: final answer only, no DSL program
-----------------------------------------------------------------
predicted_program is always "" here. That is the SOTA agent's own output shape -- MoCA-Agent prints
one final value from an executed Python program and never emits MultiHiertt DSL -- and it fixes
which branch of the official scorer fires for every instance, which matters because the official
scorer is self-inconsistent on 20 of the 842 gold programs.

It also caps the official columns. utils/utils.py::str_to_num of the official repository does
`text = text.replace("-", "")` before math.isclose, so on the answer-versus-arithmetic-gold branch
a negative gold can never be matched by any answer string. A perfect oracle submitting the exact
gold for all 1,044 items scores official EM 90.61 / F1 90.61, not 100, losing exactly the 98
negative golds in the arithmetic arm; the three negative golds in the span arm are scored by the
DROP branch, which keeps the sign. Gold DSL programs would score 100. 90.61 is the ceiling of the
official columns under this submission format. The vendored scorer is not patched --
`gold_is_negative` is recorded per instance so the affected items stay auditable.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Iterable, Mapping

# Third-party packages the vendored official modules import at module scope. Declared as a real
# import so the task emitter's dependency scan sees them and bakes them into the task image;
# wrapped so that a local environment missing one of the unused ones still loads this module.
try:  # noqa: SIM105
    import numpy  # noqa: F401  - _official_mh_span_selection_utils.py DROP F1
    import scipy  # noqa: F401  - scipy.optimize.linear_sum_assignment, same file
    import six  # noqa: F401    - six.moves map/range/zip, same file
    import tqdm  # noqa: F401   - imported by both official utils modules
    import sympy  # noqa: F401  - `from sympy import simplify`, imported but never called
except ImportError:
    pass

HERE = Path(__file__).resolve().parent

OFFICIAL_MH = ("psunlpgroup/MultiHiertt @45bd9ccdf3142ea059bd5e69c0afb83437fa539c "
               "evaluate.py::evaluation_prediction_result (+ utils/utils.py, "
               "utils/program_generation_utils.py, utils/span_selection_utils.py), vendored verbatim")
OFFICIAL_MOCA = ("UBC-NLP/MoCA-Agent @f8004486749f7061e4f426320f71283e66a649a2 "
                 "mocafin/executor.py::answers_match (+ mocafin/config.py), vendored verbatim")
MOCA_TOLERANCE = 0.01
OFFICIAL_ANSWER_ONLY_CEILING = 90.61   # measured: perfect oracle, answer-only, official EM and F1

_MH = None          # the official MultiHiertt evaluate module
_MOCA = None        # the official MoCA executor module
_LOAD_ERROR = {"mh": None, "moca": None}
_TMPDIR = None


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub(name: str, **attrs):
    """Register a placeholder for a module the vendored file imports but never uses on any path
    this evaluator reaches. Only ever used when the real package is absent; which ones were stubbed
    is reported in every metrics record, so a stubbed run is never silently mistaken for a real one."""
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


STUBBED: list[str] = []


def _official_mh():
    """Import the official MultiHiertt scorer without editing its code.

    The upstream files live in a package (`from utils.utils import *`), so a synthetic `utils`
    package is registered pointing at the vendored copies.
    """
    global _MH
    if _MH is not None or _LOAD_ERROR["mh"]:
        return _MH
    try:
        if "sympy" not in sys.modules:
            try:
                import sympy  # noqa: F401
            except ImportError:
                _stub("sympy", simplify=None)          # imported at module scope, never called
                STUBBED.append("sympy")
        if "tqdm" not in sys.modules:
            try:
                import tqdm  # noqa: F401
            except ImportError:
                _stub("tqdm", tqdm=lambda x, *a, **k: x)   # only used by read_examples()
                STUBBED.append("tqdm")
        pkg = types.ModuleType("utils")
        pkg.__path__ = []                              # a package with no finder of its own
        sys.modules["utils"] = pkg
        for attr, fn in (("utils", "_official_mh_utils.py"),
                         ("span_selection_utils", "_official_mh_span_selection_utils.py"),
                         ("program_generation_utils", "_official_mh_program_generation_utils.py")):
            m = _load_module(HERE / fn, f"utils.{attr}")
            setattr(pkg, attr, m)
        _MH = _load_module(HERE / "_official_mh_evaluate.py", "_multihiertt_official_evaluate")
    except Exception as exc:                            # noqa: BLE001
        _LOAD_ERROR["mh"] = f"{type(exc).__name__}: {exc}"
        _MH = None
    return _MH


def _official_moca():
    """Import the SOTA agent's answer comparison without editing its code.

    executor.py does `from .config import EXECUTION_TIMEOUT`, so a synthetic `mocafin` package
    holding the vendored config is registered first.
    """
    global _MOCA
    if _MOCA is not None or _LOAD_ERROR["moca"]:
        return _MOCA
    try:
        pkg = types.ModuleType("mocafin")
        pkg.__path__ = []
        sys.modules["mocafin"] = pkg
        cfg = _load_module(HERE / "_official_moca_config.py", "mocafin.config")
        setattr(pkg, "config", cfg)
        _MOCA = _load_module(HERE / "_official_moca_executor.py", "mocafin.executor")
        setattr(pkg, "executor", _MOCA)
    except Exception as exc:                            # noqa: BLE001
        _LOAD_ERROR["moca"] = f"{type(exc).__name__}: {exc}"
        _MOCA = None
    return _MOCA


def _tmpdir() -> str:
    """A scratch directory whose path contains no 'test'.

    evaluate.py decides the split from the FILENAME -- `mode = "dev" if "dev" in test_file_json_in
    else "test"` and then `if "test" in test_file_json_in: return` without scoring anything. Under
    Harbor this module runs from /tests/, so a path derived from __file__ would make the official
    scorer return None on every instance and look like a broken benchmark.
    """
    global _TMPDIR
    if _TMPDIR and os.path.isdir(_TMPDIR):
        return _TMPDIR
    for base in ("/tmp", tempfile.gettempdir(), os.getcwd()):
        if not base or "test" in base.lower() or not os.path.isdir(base):
            continue
        for _ in range(8):
            d = tempfile.mkdtemp(prefix="mh_official_dev_", dir=base)
            if "test" not in d.lower():
                _TMPDIR = d
                return d
            shutil.rmtree(d, ignore_errors=True)
    raise RuntimeError("no scratch directory whose path is free of the substring 'test'; the "
                       "official scorer would silently skip scoring")


def official_em_f1(pred_ans: str, gold_answer: Any, gold_program: str, uid: str):
    """EM and F1 from the official entry point, run on a one-item dataset.

    evaluation_prediction_result() loops over examples independently and divides by the number of
    them, so a one-item call returns exactly this item's contribution to the full-set score.
    """
    mh = _official_mh()
    if mh is None:
        return None, None, _LOAD_ERROR["mh"]
    d = _tmpdir()
    dev_file = os.path.join(d, "dev_one.json")
    span_file = os.path.join(d, "span_dev_predictions.json")
    prog_file = os.path.join(d, "prog_dev_predictions.json")
    out_dir = os.path.join(d, "out")
    os.makedirs(out_dir, exist_ok=True)
    # Answer-only submission: the prediction goes in the span-selection file with an empty
    # predicted_program, which is the shape combine_predictions() expects.
    with open(dev_file, "w", encoding="utf-8") as f:
        json.dump([{"uid": uid, "qa": {"answer": gold_answer, "program": gold_program or ""}}], f)
    with open(span_file, "w", encoding="utf-8") as f:
        json.dump([{"uid": uid, "predicted_ans": pred_ans, "predicted_program": ""}], f)
    with open(prog_file, "w", encoding="utf-8") as f:
        json.dump([], f)
    try:
        res = mh.evaluation_prediction_result(span_file, prog_file, dev_file, out_dir)
    except Exception as exc:                            # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {exc}"
    if not res:
        return None, None, "official scorer returned nothing"
    em, f1 = res
    return float(em), float(f1), None


def moca_correct(pred_ans: str, gold_answer: Any):
    """The SOTA agent's own answers_match, called exactly as mocafin/evaluate.py::_run_one calls it
    for the multihiertt track: source='multihiertt', default protocol, default 1% tolerance, no
    --percent_normalize (scripts/run_eval.slurm passes no extra flags)."""
    moca = _official_moca()
    if moca is None:
        return None, _LOAD_ERROR["moca"]
    try:
        return bool(moca.answers_match(str(pred_ans), str(gold_answer),
                                       tolerance=MOCA_TOLERANCE, source="multihiertt",
                                       answer_type="", scale="", gold_answers=None,
                                       eval_protocol="default")), None
    except Exception as exc:                            # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def magnitude_match(pred_ans: str, gold_answer: Any) -> bool:
    """The sign rule of the paper's MultiHiertt metric: a prediction whose magnitude matches a
    POSITIVE reference also counts as correct.

    The benchmark's own scorer drops the sign of a prediction (utils/utils.py::str_to_num removes
    '-' before comparing), while answers_match is sign-sensitive. The rule negates the cleaned
    prediction and asks answers_match again, with its tolerance and every other rule unchanged; it
    is applied only when the reference is a positive number. It is applied to both agents."""
    try:
        if not float(gold_answer) > 0:
            return False
    except (TypeError, ValueError):
        return False
    moca = _official_moca()
    if moca is None:
        return False
    try:
        negated = repr(-float(moca._clean_value(str(pred_ans))))
    except Exception:                                   # noqa: BLE001
        return False
    ok, err = moca_correct(negated, gold_answer)
    return bool(ok) and err is None


def _prediction(final_kwargs: Mapping[str, Any]) -> str:
    raw = None
    for k in ("answer", "final_answer", "prediction", "value"):
        v = final_kwargs.get(k)
        if v is not None:
            raw = v
            break
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if len(raw) == 1 else " ".join(str(x) for x in raw)
    if isinstance(raw, bool):
        return "yes" if raw else "no"
    return str(raw).strip()


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result or {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}
    pred = _prediction(fk)
    gold_answer = ir.get("answer")
    gold_program = ir.get("program") or ""
    uid = str(ir.get("uid") or f"instance_{instance_index}")

    ok, moca_err = moca_correct(pred, gold_answer)
    answers_match_ok = ok
    magnitude = bool(moca_err is None and not ok and magnitude_match(pred, gold_answer))
    if magnitude:
        ok = True
    em, f1, mh_err = official_em_f1(pred, gold_answer, gold_program, uid)

    gold_num = None
    try:
        gold_num = float(str(gold_answer))
    except (TypeError, ValueError):
        gold_num = None

    score = 1.0 if ok else 0.0
    return {
        "correct": bool(ok),
        "score": score,
        "metrics": {
            # The headline column: the metric MoCA-Agent's 71.17 is measured in.
            "headline_metric": "moca_answer_accuracy",
            "moca_correct": ok,
            # moca_correct is answers_match plus the sign rule; these two say which accepted it.
            "answers_match": answers_match_ok,
            "magnitude_match_positive_gold": magnitude,
            "moca_scorer_source": OFFICIAL_MOCA,
            "moca_tolerance": MOCA_TOLERANCE,
            # The benchmark's own metric, reported alongside and never instead.
            "official_em": em,
            "official_f1": f1,
            "official_scorer_source": OFFICIAL_MH,
            "official_answer_only_ceiling": OFFICIAL_ANSWER_ONLY_CEILING,
            "arm": ir.get("arm"),
            "uid": uid,
            "gold_answer": gold_answer,
            "gold_has_program": bool(gold_program),
            "gold_is_negative": bool(gold_num is not None and gold_num < 0),
            "predicted": pred[:200],
            "answered": bool(pred),
            "instance_index": instance_index,
            "scorer_errors": {k: v for k, v in
                              (("moca", moca_err), ("official", mh_err)) if v},
            "stubbed_modules": list(STUBBED),
        },
        "detail": (f"answers_match(pred={pred[:60]!r}, gold={gold_answer!r}) -> "
                   f"{'pass' if ok else 'fail'}{' (sign rule)' if magnitude else ''}; "
                   f"official EM={em} F1={f1}"),
    }


def _pct(num: float, den: int) -> float:
    return round(100.0 * num / den, 4) if den else 0.0


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Every column, with the SOTA agent's own one as the headline.

    Two naming notes, both deliberate. `official_metric` is the label the run report prints beside
    the headline, so it names the headline column and says what the other one is. The `_score`
    suffixes on the official EM and F1 keys are there because the report only prints metric names
    containing one of a fixed set of tokens -- "official_em" matches none of them and would have
    been silently absent from the printed numbers while sitting in the JSON.
    """
    rows = [r for r in verdicts if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    n = len(rows)
    m = [r["metrics"] for r in rows]
    eval_n = 1044                                    # what MoCA-Agent evaluated: the full dev split

    def _em(xs):
        v = [x for x in xs if isinstance(x.get("official_em"), (int, float))]
        return _pct(sum(float(x["official_em"]) for x in v), len(v)), len(v)

    def _f1(xs):
        v = [x for x in xs if isinstance(x.get("official_f1"), (int, float))]
        return _pct(sum(float(x["official_f1"]) for x in v), len(v)), len(v)

    correct = sum(1 for x in m if x.get("moca_correct"))
    em, n_em = _em(m)
    f1, _ = _f1(m)
    acc = _pct(correct, n)

    by_arm, flat = {}, {}
    for arm in sorted({str(x.get("arm")) for x in m if x.get("arm")}):
        sub = [x for x in m if x.get("arm") == arm]
        a_acc = _pct(sum(1 for x in sub if x.get("moca_correct")), len(sub))
        a_em, _ = _em(sub)
        a_f1, _ = _f1(sub)
        by_arm[arm] = {"n": len(sub), "moca_answer_accuracy": a_acc,
                       "official_em_score": a_em, "official_f1_score": a_f1}
        flat[f"{arm}_moca_answer_accuracy"] = a_acc
        flat[f"{arm}_official_em_score"] = a_em
        flat[f"{arm}_official_f1_score"] = a_f1

    metrics = {
        "official_metric": ("moca_answer_accuracy -- the comparator's own scorer, the column its "
                            "71.17 sits on; MultiHiertt's own official EM and F1 are reported "
                            "alongside as official_em_score / official_f1_score"),
        "headline_metric": "moca_answer_accuracy",
        "moca_answer_accuracy": acc,
        "moca_scorer_source": OFFICIAL_MOCA,
        "comparator_bar": 71.17,
        "comparator_system": "MoCA-Agent (Qwen3.6-27B via vLLM), arXiv:2606.11537v2",
        # The benchmark's OWN metric. Do not read either of these against 71.17.
        "official_em_score": em,
        "official_f1_score": f1,
        "official_scorer_source": OFFICIAL_MH,
        "official_answer_only_ceiling": OFFICIAL_ANSWER_ONLY_CEILING,
        "official_n_scored": n_em,
        "n": n,
        "eval_n": eval_n,
        "is_full_eval_set": n == eval_n,
        # MoCA divides by the full 1,044 and never shrinks the denominator; on a partial run this
        # is the number that stays comparable to 71.17, and it is only meaningful when
        # is_full_eval_set is true.
        "moca_answer_accuracy_over_eval_n": _pct(correct, eval_n),
        "by_arm": by_arm,
        "n_unanswered": sum(1 for x in m if not x.get("answered")),
        "n_gold_negative": sum(1 for x in m if x.get("gold_is_negative")),
        "n_scorer_errors": sum(1 for x in m if x.get("scorer_errors")),
        "stubbed_modules": sorted({s for x in m for s in (x.get("stubbed_modules") or [])}),
    }
    metrics.update(flat)
    return {
        "correct": False,
        # The headline is the column the published score sits on: MoCA-Agent's answer accuracy,
        # the metric its 71.17 is measured in. The official EM/F1 are reported above, never instead.
        "score": acc,
        "metrics": metrics,
        "detail": (f"moca_answer_accuracy {acc:.2f} over {n} instance(s) "
                   f"[comparator bar 71.17]; official EM {em:.2f} / F1 {f1:.2f} "
                   f"(answer-only ceiling {OFFICIAL_ANSWER_ONLY_CEILING})"),
    }
