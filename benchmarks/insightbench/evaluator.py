"""Grader for InsightBench. The benchmark's own scorer, copied and called.

What is scored, and in which column
-----------------------------------
Headline = insight-level G-Eval with a gpt-4o judge, Eq. 1, macro-averaged over datasets.
That is the column in which the SOTA agent reports: DataSTORM (gpt-5) 61.9, AgentPoirot (gpt-5)
47.1, both from arXiv:2604.06474v2 Table 1; DataSTORM's released per-instance files average to
61.867 / 47.081.

It is not the benchmark paper's headline column. InsightBench Sec 2.2 says "We use
LLaMA-3-Eval as the primary metric" and its Table 1 reads 0.60 for AgentPoirot(gpt-4o) under
a Llama-3-70B judge. G-Eval/gpt-4o is an official, shipped, default code path
(benchmarks.evaluate_insights(score_name="g_eval"); eval_utils.compute_g_eval defaults
model_name="gpt-4o") and the benchmark reports it in its own Table 4 -- but it is a different
judge, so the number this file produces must not be placed beside the paper's 0.60.

The copied code
---------------
From github.com/ServiceNow/insight-bench @ 33c27c1282cb7ed73267d36fb84e27b6ea8aac2b (MIT). Each
file here is the upstream file with an origin header of comment lines added above it; the sha256
values are those of the upstream files.
  _official_eval_utils.py    <- insightbench/utils/eval_utils.py
                                sha256 63ada21de6f2ace9b4d008ed080664f295c438458f03d29c697603e270edb1ba
  _official_metrics.py       <- insightbench/metrics.py
                                sha256 aa9a198d84cb746a55edc184869536ae0bf93a41b23db75f8c7d2c3a5d5db059
  _official_metrics_utils.py <- insightbench/utils/metrics_utils.py
                                sha256 28aa1426dea667d33cf5d57c3abbf9c73270cdb7228c1b02903aa04e35ab3c45
  _official_prompts.py       <- insightbench/prompts/__init__.py
                                sha256 776090c1bbae567e1a5285f2db46fbe98045ec6cb39fb69d9596a2096acc35dc

Every per-pair number this file reports comes out of the copied
`compute_llm_eval`, unmodified: prompt = prompts.get_g_eval_prompt("basic"), temperature=0,
max_tokens=50, top_p=1, logprobs=True, top_logprobs=5, then
`re.findall(r"<rating>(\\d+)</rating>", ...)[0]`, `tokens.index(rating_str)`, top-5 logprobs
exponentiated, renormalised over the top five only, non-digit alternatives scored as rating 0,
and the expectation taken. Divided by 10.0 exactly where metrics.compute_g_eval_o2m divides.
The score is therefore a logprob-weighted soft rating, not the integer the judge printed, and the
judge endpoint must return `top_logprobs`.

Two code paths (they give the same value on a deterministic stub judge):
  threaded (default)  the copied per-pair function called in a thread pool, then Eq. 1's
                      argmax-per-gold and mean, replicating the last lines of
                      metrics.compute_g_eval_o2m. Needed because one instance is up to
                      |gold| x |pred| = 8 x 90 = 720 judge calls and the emitted task gives
                      the verifier 300 s.
  official            metrics.compute_g_eval_o2m itself, serial, with only `eu.compute_g_eval`
                      redirected at the injected client (upstream builds its own OpenAI()
                      with no base_url, so it cannot reach another endpoint). Set
                      INSIGHTBENCH_SCORER=official.

The one behavioural patch, and why
----------------------------------
Upstream's compute_llm_eval is `while True: try: ... except Exception as e: print(f"{e},
Sleeping for 100 seconds...")` -- the catch-all prints "Sleeping" and neither sleeps nor
breaks. At temperature 0 a deterministic parse failure (the judge omits the tags -> IndexError
from `[0]`; the rating tokenises across two tokens -> ValueError from `tokens.index`) is an
infinite, billed busy-loop. The injected client counts attempts per pair and, past the cap,
raises a BaseException subclass, which `except Exception` does not catch, so the copied loop
terminates without a line of it being edited.

The same wrapper also keeps every transport error away from that loop, retrying transient ones
itself with a short backoff and converting the rest straight into the cap exception. Upstream's
two named branches (`except openai.RateLimitError` and `except openai.APIError`) each
`time.sleep(100)`, and openai.APIError is the base class of ordinary 4xx errors too, so one bad
request would use a third of the verifier's 300 s budget.

Neither changes any score: a capped pair is reported as a failure, never as a zero.

What else is reported, alongside and never instead
--------------------------------------------------
insight_level_at_budget_12 (the baseline's budget), insight_level_nonempty_golds (13 of the
428 golds are empty strings and are still scored by the official metric),
insight_level_table_weighted (the 100 instances rest on 48 distinct tables; one serves 31),
summary_level_geval_native, per-domain means, and a cluster-robust paired interval against
DataSTORM's published per-instance scores.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import statistics
import sys
import threading
import time
import types
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping

# Imported here, at top level, so the task emitter's dependency scan installs them into the
# verifier image: it reads THIS file's imports, not the vendored files' imports.
import numpy  # noqa: F401  (used by the vendored scorer)
import openai  # noqa: F401  (used by the vendored scorer; also marks this an LLM-judge grader)
import requests  # noqa: F401  (imported at module scope by the vendored eval_utils)

try:
    import tqdm  # noqa: F401  (imported by the vendored metrics.py)
except Exception:  # pragma: no cover - stubbed below when absent
    tqdm = None

OFFICIAL_EVAL_UTILS = "_official_eval_utils.py"
OFFICIAL_METRICS = "_official_metrics.py"
OFFICIAL_METRICS_UTILS = "_official_metrics_utils.py"
OFFICIAL_PROMPTS = "_official_prompts.py"

SCORER_SOURCE = (
    "ServiceNow/insight-bench @33c27c1282cb7ed73267d36fb84e27b6ea8aac2b -- "
    "insightbench/utils/eval_utils.py::compute_llm_eval (per pair, verbatim) and "
    "insightbench/metrics.py::compute_g_eval_o2m (Eq. 1 aggregation), judge gpt-4o, "
    "top_logprobs=5, score/10.0"
)
OFFICIAL_METRIC_NAME = "insight_level_geval_o2m"
# The judge is gpt-4o, the model DataSTORM's published 61.9 was graded with. The soft score
# renormalises the judge's top-5 logprobs, so a model that refuses logprobs or returns fewer
# alternatives cannot stand in for it. Set INSIGHTBENCH_JUDGE_MODEL (or JUDGE_MODEL) to the name
# under which the endpoint serves the judge.
DEFAULT_JUDGE_MODEL = "gpt-4o"
DEFAULT_INSIGHT_BUDGET = 90       # pre-declared; DataSTORM's median was 90 (min 55, max 93)
BASELINE_INSIGHT_BUDGET = 12      # AgentPoirot emitted exactly 12 on every instance
DEFAULT_WORKERS = 16
DEFAULT_MAX_ATTEMPTS = 6

_LOAD_LOCK = threading.Lock()
_OFFICIAL: dict[str, Any] | None = None
_CLIENT_LOCK = threading.Lock()
_SHARED_CLIENT: Any = None
_CALLS: dict[str, Any] = {"judge_calls": 0, "pair_failures": 0, "last_failure": None}
_CALLS_LOCK = threading.Lock()


class JudgeGaveUp(BaseException):
    """Raised past the attempt cap. A BaseException on purpose: the vendored retry loop
    catches Exception, so anything less would be swallowed and the loop would spin forever."""


# --------------------------------------------------------------------------------------
# Loading the vendored upstream modules
# --------------------------------------------------------------------------------------
def _load_module(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _official() -> dict[str, Any]:
    """Import the four copied upstream files under a synthetic `insightbench` package.

    The copied eval_utils opens with `import evaluate` and `import pandas as pd`, neither of
    which the scoring path touches (`evaluate` backs compute_rouge_score, `pd` backs the m2m
    helpers). Where they are not installed a stub module is put in sys.modules so the verifier
    image does not have to carry Hugging Face `datasets` to run a gpt-4o judge. The code of the
    functions this file calls is unchanged.
    """
    global _OFFICIAL
    if _OFFICIAL is not None:
        return _OFFICIAL
    with _LOAD_LOCK:
        if _OFFICIAL is not None:
            return _OFFICIAL
        here = Path(__file__).resolve().parent
        for name in ("evaluate", "pandas"):
            if name not in sys.modules:
                try:
                    __import__(name)
                except Exception:  # noqa: BLE001
                    sys.modules[name] = types.ModuleType(name)
        if "tqdm" not in sys.modules or not hasattr(sys.modules["tqdm"], "tqdm"):
            stub = types.ModuleType("tqdm")
            stub.tqdm = lambda it, **kw: it            # noqa: E731
            sys.modules["tqdm"] = stub

        pkg = types.ModuleType("insightbench")
        pkg.__path__ = []  # type: ignore[attr-defined]
        utils = types.ModuleType("insightbench.utils")
        utils.__path__ = []  # type: ignore[attr-defined]
        sys.modules["insightbench"] = pkg
        sys.modules["insightbench.utils"] = utils

        prompts = _load_module(here / OFFICIAL_PROMPTS, "insightbench.prompts")
        pkg.prompts = prompts
        eu = _load_module(here / OFFICIAL_EVAL_UTILS, "insightbench.utils.eval_utils")
        utils.eval_utils = eu
        mu = _load_module(here / OFFICIAL_METRICS_UTILS, "insightbench.utils.metrics_utils")
        utils.metrics_utils = mu
        metrics = _load_module(here / OFFICIAL_METRICS, "insightbench.metrics")
        pkg.metrics = metrics
        _OFFICIAL = {"prompts": prompts, "eval_utils": eu, "metrics_utils": mu, "metrics": metrics}
        return _OFFICIAL


# --------------------------------------------------------------------------------------
# The judge client: upstream's call, with a cap on it
# --------------------------------------------------------------------------------------
def _resolve_model(name: str) -> str:
    """The judge model name as the endpoint knows it.

    The name is passed through unchanged. An endpoint that serves the judge under another name
    is handled by setting INSIGHTBENCH_JUDGE_MODEL (or JUDGE_MODEL) to that name.
    """
    return name


def judge_model() -> str:
    return _resolve_model(os.environ.get("INSIGHTBENCH_JUDGE_MODEL") or os.environ.get("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL)


def _shared_client() -> Any:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is not None:
        return _SHARED_CLIENT
    with _CLIENT_LOCK:
        if _SHARED_CLIENT is None:
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. This benchmark's official metric is an LLM judge; "
                    "run the verifier with --ve OPENAI_API_KEY=... (and --ve OPENAI_BASE_URL=... "
                    "for a gateway). Without it no score exists -- a 0.0 here would be a fiction.")
            kwargs: dict[str, Any] = {"api_key": key}
            base = os.environ.get("OPENAI_BASE_URL")
            if base:
                kwargs["base_url"] = base
            _SHARED_CLIENT = openai.OpenAI(**kwargs)
    return _SHARED_CLIENT


class _CappedPairClient:
    """One-pair view of the shared client: counts attempts, absorbs rate limits, then gives up.

    The vendored `compute_llm_eval` only ever touches `client.chat.completions.create`, so this
    object answers `.chat` and `.completions` with itself.
    """

    def __init__(self, shared: Any, cap: int = DEFAULT_MAX_ATTEMPTS):
        self._shared = shared
        self._cap = cap
        self.attempts = 0
        self.last_error: str | None = None

    @property
    def chat(self):  # noqa: D401
        return self

    @property
    def completions(self):
        return self

    def create(self, **kw):
        while True:
            self.attempts += 1
            if self.attempts > self._cap:
                raise JudgeGaveUp(
                    f"judge gave up after {self._cap} attempts on one (prediction, gold) pair")
            with _CALLS_LOCK:
                _CALLS["judge_calls"] += 1
            try:
                return self._shared.chat.completions.create(**kw)
            except JudgeGaveUp:
                raise
            except Exception as exc:  # noqa: BLE001
                # NO transport error is ever handed back to the vendored loop. Upstream's two
                # named branches (`except openai.RateLimitError` and `except openai.APIError`)
                # both `time.sleep(100)`, and openai.APIError is the base class of ordinary 4xx
                # errors too, so a single bad request inside a 300 s verifier would burn the
                # whole budget sleeping. Retries happen here, briefly, and then stop.
                self.last_error = f"{type(exc).__name__}: {exc}"[:200]
                status = getattr(exc, "status_code", None)
                transient = status in (408, 409, 429, 500, 502, 503, 504) or any(
                    isinstance(exc, getattr(openai, n, ()))
                    for n in ("RateLimitError", "APIConnectionError", "APITimeoutError",
                              "InternalServerError"))
                if not transient or self.attempts >= self._cap:
                    raise JudgeGaveUp(f"judge call failed: {self.last_error}") from None
                time.sleep(min(2 ** (self.attempts - 1), 8) * 0.5)


def pair_score(pred_insight: str, gt_insight: str, model: str | None = None) -> float | None:
    """One (prediction, gold) pair through the vendored scorer. None means the judge failed.

    `eu.compute_g_eval(pred, gt, top_logprobs=5) / 10.0` is what metrics.compute_g_eval_o2m
    calls; compute_g_eval is a two-line wrapper that builds `OpenAI(api_key=...)` with no
    base_url, so the client is injected and `compute_llm_eval` -- the function that does the
    work -- is called directly, in upstream's argument order (prediction first, gold second).
    """
    off = _official()
    client = _CappedPairClient(_shared_client())
    try:
        raw = off["eval_utils"].compute_llm_eval(
            client, pred_insight, gt_insight, model or judge_model(), 5)
    except JudgeGaveUp as exc:
        with _CALLS_LOCK:
            _CALLS["pair_failures"] += 1
            _CALLS["last_failure"] = f"{exc} (last transport error: {client.last_error})"
        return None
    except Exception as exc:  # noqa: BLE001 - a hard failure is a failure, never a zero
        with _CALLS_LOCK:
            _CALLS["pair_failures"] += 1
            _CALLS["last_failure"] = f"{type(exc).__name__}: {exc}"[:200]
        return None
    return float(raw) / 10.0


def _workers() -> int:
    try:
        return max(1, int(os.environ.get("INSIGHTBENCH_JUDGE_WORKERS", DEFAULT_WORKERS)))
    except ValueError:
        return DEFAULT_WORKERS


def score_matrix(pred_insights: list[str], gt_insights: list[str],
                 model: str | None = None) -> list[list[float | None]]:
    """[gold][pred] soft scores, one vendored judge call each, in a thread pool."""
    jobs = [(gi, pi) for gi in range(len(gt_insights)) for pi in range(len(pred_insights))]
    out: list[list[float | None]] = [[None] * len(pred_insights) for _ in gt_insights]
    if not jobs:
        return out
    with ThreadPoolExecutor(max_workers=min(_workers(), len(jobs))) as ex:
        futs = {ex.submit(pair_score, pred_insights[pi], gt_insights[gi], model): (gi, pi)
                for gi, pi in jobs}
        for fut in futs:
            gi, pi = futs[fut]
            out[gi][pi] = fut.result()
    return out


def o2m_from_matrix(matrix: list[list[float | None]], pred_insights: list[str],
                    gt_insights: list[str], budget: int | None = None):
    """Eq. 1 over a precomputed matrix. Replicates metrics.compute_g_eval_o2m verbatim:

        best_pred_id = np.argmax(scores_list[gt_id])
        score_dict.append({"pred_insight": ..., "gt_insight": ..., "score": ...})
        score = np.mean([score["score"] for score in score_dict])

    with two explicit decisions upstream does not have to make, because upstream crashes there:
      * a pair the judge failed on is dropped from that gold's pool rather than counted as 0.0;
      * a gold with an EMPTY pool (no predictions at all, or every pair failed) scores 0.0 and
        is counted in `n_unscored_golds`. np.argmax([]) raises.
    """
    score_dict, unscored = [], 0
    for gi, gt in enumerate(gt_insights):
        row = matrix[gi][: budget] if budget else matrix[gi]
        pool = [(s, pi) for pi, s in enumerate(row) if s is not None]
        if not pool:
            unscored += 1
            score_dict.append({"pred_insight": None, "gt_insight": gt, "score": 0.0,
                               "unscored": True})
            continue
        best_score, best_pi = max(pool, key=lambda t: (t[0], -t[1]))
        score_dict.append({"pred_insight": pred_insights[best_pi], "gt_insight": gt,
                           "score": float(best_score)})
    score = statistics.fmean([s["score"] for s in score_dict]) if score_dict else 0.0
    return score, score_dict, unscored


def official_o2m(pred_insights: list[str], gt_insights: list[str], model: str | None = None):
    """metrics.compute_g_eval_o2m itself, serial, with only the client redirected.

    Enabled with INSIGHTBENCH_SCORER=official. Kept because it is the actual upstream
    aggregation function; the threaded path above is asserted equal to it on a stub judge.
    """
    off = _official()
    eu, metrics = off["eval_utils"], off["metrics"]
    with _LOAD_LOCK:
        original = eu.compute_g_eval

        def _patched(answer, gt_answer, model_name=None, top_logprobs=None):
            client = _CappedPairClient(_shared_client())
            return eu.compute_llm_eval(client, answer, gt_answer, model or judge_model(),
                                       top_logprobs)

        eu.compute_g_eval = _patched
        try:
            return metrics.compute_g_eval_o2m(pred_insights, gt_insights)
        finally:
            eu.compute_g_eval = original


def summary_score(pred_summary: str, gt_summary: str, model: str | None = None) -> float | None:
    """benchmarks.evaluate_summary(pred, gt, score_name="g_eval") -> metrics_utils.score_insight
    -> compute_g_eval(pred, gt, top_logprobs=5) / 10.0. One pair, same vendored scorer."""
    return pair_score(pred_summary, gt_summary, model)


# --------------------------------------------------------------------------------------
# Per-instance scoring
# --------------------------------------------------------------------------------------
def _as_insight_list(raw: Any) -> list[str]:
    """The agent's `insights` field, normalised to a list of non-empty strings.

    A JSON list is the asked-for shape; a newline- or bullet-separated string is accepted
    because refusing it would score formatting rather than analysis.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p.strip(" \t-*\u2022") for p in raw.replace("\r", "").split("\n")]
        return [p for p in parts if p.strip()]
    if isinstance(raw, Mapping):
        raw = list(raw.values())
    if isinstance(raw, (list, tuple)):
        out = []
        for x in raw:
            if isinstance(x, Mapping):
                x = x.get("insight") or x.get("text") or json.dumps(x, ensure_ascii=False)
            s = str(x).strip()
            if s:
                out.append(s)
        return out
    return [str(raw).strip()] if str(raw).strip() else []


def insight_budget() -> int:
    try:
        return max(1, int(os.environ.get("INSIGHTBENCH_INSIGHT_BUDGET", DEFAULT_INSIGHT_BUDGET)))
    except ValueError:
        return DEFAULT_INSIGHT_BUDGET


def evaluate(workspace_dir, final_kwargs, instance_result, *, instance_index):
    del workspace_dir
    ir = instance_result if isinstance(instance_result, Mapping) else {}
    fk = final_kwargs if isinstance(final_kwargs, Mapping) else {}
    gt_insights = [str(x) for x in (ir.get("insights") or [])]
    gt_summary = str(ir.get("summary") or "")
    budget = insight_budget()

    preds_all = _as_insight_list(fk.get("insights") if fk.get("insights") is not None
                                 else fk.get("answer"))
    preds = preds_all[:budget]
    pred_summary = str(fk.get("summary") or "").strip()

    base_metrics = {
        "official_metric": OFFICIAL_METRIC_NAME,
        "scorer_source": SCORER_SOURCE,
        "judge_model": judge_model(),
        "insight_budget": budget,
        "flag": ir.get("flag"),
        "domain": ir.get("domain"),
        "cluster_id": ir.get("cluster_id"),
        "instance_index": instance_index,
        "n_gold_insights": len(gt_insights),
        "n_gold_insights_empty": sum(1 for g in gt_insights if not g.strip()),
        "n_pred_submitted": len(preds_all),
        "n_pred_scored": len(preds),
        "comparator_published": ir.get("comparator_published") or {},
    }

    if not gt_insights:
        return {"correct": False, "score": 0.0,
                "metrics": {**base_metrics, "stage": "no_gold"},
                "detail": "instance carries no gold insights"}

    try:
        _shared_client()
    except RuntimeError as exc:
        # No judge, no score. Reported as a preflight failure, and aggregate() refuses to fold
        # it into the headline, because a 0.0 here would be indistinguishable from an agent
        # that answered nothing.
        return {"correct": False, "score": 0.0,
                "metrics": {**base_metrics, "stage": "preflight", "error": str(exc)},
                "detail": f"PREFLIGHT: {exc}"}

    calls_before = dict(_CALLS)
    scorer = os.environ.get("INSIGHTBENCH_SCORER", "threaded")
    if not preds:
        matrix = [[] for _ in gt_insights]
        insight_level, score_dict, unscored = 0.0, [
            {"pred_insight": None, "gt_insight": g, "score": 0.0, "unscored": True}
            for g in gt_insights], len(gt_insights)
        at12 = 0.0
        # None, not 0.0, when every gold on this instance is an empty string (flag-36): the
        # non-empty-gold column has no value there and must not be averaged as a zero.
        nonempty = 0.0 if any(g.strip() for g in gt_insights) else None
    elif scorer == "official":
        insight_level, score_dict = official_o2m(preds, gt_insights)
        unscored = 0
        matrix = None
        at12 = None
        nonempty = None
    else:
        matrix = score_matrix(preds, gt_insights)
        insight_level, score_dict, unscored = o2m_from_matrix(matrix, preds, gt_insights)
        at12, _, _ = o2m_from_matrix(matrix, preds, gt_insights, budget=BASELINE_INSIGHT_BUDGET)
        keep = [gi for gi, g in enumerate(gt_insights) if g.strip()]
        if keep:
            nonempty = statistics.fmean([score_dict[gi]["score"] for gi in keep])
        else:
            nonempty = None

    summ = summary_score(pred_summary, gt_summary) if pred_summary else 0.0

    metrics = {
        **base_metrics,
        "insight_level_geval": round(float(insight_level), 6),
        "insight_level_at_budget_12": (round(float(at12), 6) if at12 is not None else None),
        "insight_level_nonempty_golds": (round(float(nonempty), 6)
                                         if nonempty is not None else None),
        "summary_level_geval_native": (round(float(summ), 6) if summ is not None else None),
        "n_unscored_golds": unscored,
        "judge_calls": _CALLS["judge_calls"] - calls_before["judge_calls"],
        "pair_failures": _CALLS["pair_failures"] - calls_before["pair_failures"],
        "last_judge_failure": (_CALLS["last_failure"]
                               if _CALLS["pair_failures"] != calls_before["pair_failures"]
                               else None),
        "scorer_path": scorer,
        "per_gold": [{"gt_insight": str(s["gt_insight"])[:200],
                      "best_pred": (str(s["pred_insight"])[:200]
                                    if s.get("pred_insight") else None),
                      "score": round(float(s["score"]), 6)} for s in score_dict],
    }
    return {
        "correct": False,   # a soft [0,1] judge score; there is no per-instance "correct"
        "score": round(float(insight_level), 6),
        "metrics": metrics,
        "detail": (f"insight-level G-Eval ({judge_model()} judge) {insight_level:.4f} over "
                   f"{len(gt_insights)} gold insights from {len(preds)} predictions "
                   f"(budget {budget}); summary {summ if summ is None else round(summ, 4)}"),
    }


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------
def _cluster_robust_se(diffs: list[float], clusters: list[str]) -> float | None:
    """CR0 standard error of a mean under clustering. Reproduces the published check exactly:
    on DataSTORM vs AgentPoirot over the 100 released instances it returns 0.0457 against a
    naive 0.0177 (design effect 6.67, t 8.36 -> 3.24, 48 clusters)."""
    n = len(diffs)
    if n < 2:
        return None
    m = statistics.fmean(diffs)
    by = defaultdict(float)
    for d, c in zip(diffs, clusters):
        by[c] += d - m
    return math.sqrt(sum(v * v for v in by.values())) / n


def _paired(rows, key: str, clusters: list[str], ours: list[float]):
    theirs, mine, cl = [], [], []
    for r, o, c in zip(rows, ours, clusters):
        v = (r["metrics"].get("comparator_published") or {}).get(key)
        if v is None:
            continue
        theirs.append(float(v))
        mine.append(o)
        cl.append(c)
    if len(theirs) < 2:
        return None
    diffs = [a - b for a, b in zip(mine, theirs)]
    m = statistics.fmean(diffs)
    naive = statistics.stdev(diffs) / math.sqrt(len(diffs))
    cr = _cluster_robust_se(diffs, cl)
    out = {
        "n_paired": len(diffs),
        "n_clusters": len(set(cl)),
        "comparator_mean_points": round(100 * statistics.fmean(theirs), 4),
        "ours_mean_points": round(100 * statistics.fmean(mine), 4),
        "mean_diff_points": round(100 * m, 4),
        "naive_se_points": round(100 * naive, 4),
        "cluster_robust_se_points": (round(100 * cr, 4) if cr else None),
    }
    if cr and cr > 0:
        out["t_cluster_robust"] = round(m / cr, 4)
        out["design_effect"] = round((cr / naive) ** 2, 4) if naive > 0 else None
        out["effective_n"] = round(len(diffs) / ((cr / naive) ** 2), 1) if naive > 0 else None
        out["mde_80pct_power_points"] = round(100 * 2.802 * cr, 4)
        lo, hi = m - 1.96 * cr, m + 1.96 * cr
        out["ci95_points"] = [round(100 * lo, 4), round(100 * hi, 4)]
    return out


RESOLUTION_NOTE = (
    "The 100 instances are NOT 100 independent draws: they rest on 48 distinct primary tables "
    "(md5 of the CSV), one of which serves 31 instances, and flags 97-100 are four identical "
    "instances. Clustering on the table gives a design effect of 6.7 and an effective n near "
    "15, so the minimum detectable effect at 80% power is about 13 points, not the 5 a naive "
    "n=100 implies. Report cluster_robust_se, not naive_se, and do not call a difference of "
    "under ~8 points real. The published DataSTORM-AgentPoirot margin is itself weight "
    "dependent: 14.8 points instance-weighted, 8.5 points table-weighted."
)


def aggregate(verdicts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [r for r in verdicts
            if isinstance(r, Mapping) and isinstance(r.get("metrics"), Mapping)]
    pre = [r for r in rows if r["metrics"].get("stage") in ("preflight", "no_gold")]
    good = [r for r in rows if r["metrics"].get("stage") not in ("preflight", "no_gold")]
    n = len(good)

    def col(key):
        vals = [r["metrics"].get(key) for r in good]
        vals = [float(v) for v in vals if isinstance(v, (int, float))]
        return round(100 * statistics.fmean(vals), 4) if vals else None

    ours = [float(r["metrics"].get("insight_level_geval") or 0.0) for r in good]
    clusters = [str(r["metrics"].get("cluster_id") or f"__{i}") for i, r in enumerate(good)]

    by_cluster = defaultdict(list)
    for c, v in zip(clusters, ours):
        by_cluster[c].append(v)
    table_weighted = (round(100 * statistics.fmean(
        [statistics.fmean(v) for v in by_cluster.values()]), 4) if by_cluster else None)

    by_domain = defaultdict(list)
    for r, v in zip(good, ours):
        by_domain[str(r["metrics"].get("domain") or "unknown")].append(v)

    headline = col("insight_level_geval")
    return {
        "correct": False,
        "score": headline if headline is not None else 0.0,
        "metrics": {
            "official_metric": OFFICIAL_METRIC_NAME,
            "headline_column": (
                "InsightBench insight-level G-Eval (gpt-4o judge), Eq. 1 macro-averaged over "
                "the 100 datasets, x100. This is the column DataSTORM reports 61.9 in and its "
                "AgentPoirot baseline 47.1. It is NOT the InsightBench paper's LLaMA-3-Eval "
                "column (0.60); never place this number beside that one."),
            "scorer_source": SCORER_SOURCE,
            "judge_model": judge_model(),
            "insight_budget": (good[0]["metrics"].get("insight_budget") if good else None),
            "n": n,
            "n_preflight_or_no_gold": len(pre),
            "insight_level_geval": headline,
            "insight_level_at_budget_12": col("insight_level_at_budget_12"),
            "insight_level_nonempty_golds": col("insight_level_nonempty_golds"),
            "insight_level_table_weighted": table_weighted,
            "summary_level_geval_native": col("summary_level_geval_native"),
            "insight_level_by_domain": {k: round(100 * statistics.fmean(v), 4)
                                        for k, v in sorted(by_domain.items())},
            "n_by_domain": {k: len(v) for k, v in sorted(by_domain.items())},
            "n_gold_insights": sum(int(r["metrics"].get("n_gold_insights") or 0) for r in good),
            "n_gold_insights_empty": sum(int(r["metrics"].get("n_gold_insights_empty") or 0)
                                         for r in good),
            "n_pred_submitted_median": (statistics.median(
                [int(r["metrics"].get("n_pred_submitted") or 0) for r in good]) if good else None),
            "judge_calls": sum(int(r["metrics"].get("judge_calls") or 0) for r in good),
            "pair_failures": sum(int(r["metrics"].get("pair_failures") or 0) for r in good),
            "n_unscored_golds": sum(int(r["metrics"].get("n_unscored_golds") or 0) for r in good),
            "paired_vs_datastorm_gpt4o": _paired(good, "datastorm_insight_geval_gpt4o",
                                                 clusters, ours),
            "paired_vs_agentpoirot_gpt4o": _paired(good, "agentpoirot_insight_geval_gpt4o",
                                                   clusters, ours),
            "resolution_note": RESOLUTION_NOTE,
        },
        "detail": (
            f"insight-level G-Eval ({judge_model()} judge) "
            f"{headline if headline is not None else float('nan'):.2f} over {n} datasets"
            + (f"; {len(pre)} instance(s) had no judge and are EXCLUDED -- the headline is not "
               f"over the full set" if pre else "")),
    }
