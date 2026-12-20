#!/usr/bin/env python3
"""Was a trial lost to infrastructure (run it again on the same id), or is it the agent's attempt?

Each instance gets one attempt. The Codex rule (`compare/harness/rerun/lib.py:is_infra`),
applied to Claude Code: a trial that the endpoint, the API or the sandbox ended before the agent delivered
an answer is LOST: its attempt never happened, and it is run again on the same task id. Everything else
the agent did is its attempt and counts as it is: a wrong answer, a refusal by the model, a give-up, a
timeout without API trouble. A trial that delivered an answer (`verifier/detail.json:answer`) is never
lost.

Claude Code differs from Codex 0.149.1 in one way that matters here: it RETRIES 429/529/5xx itself
(Codex never retried a 429), and the retries spend the trial's 900 s agent budget. So a timeout without
an answer is infra when the stream shows API retries or API errors, or when no model reply ever arrived;
otherwise a timeout is the agent's result, as it is for Codex.

    classify(trial_dir) -> ("ok" | "infra" | "result" | "review", reason)

`ok`            finished without an exception;
`infra`         lost to infrastructure before an answer was delivered: run again on the same id. Also a trial
                in which ANOTHER model answered (a model outside the configuration's main and small model, or
                a `model_refusal_fallback` event: Claude Code's own switch after a refusal, which the
                comparison turns off with CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1): it did not run under the
                configuration, so it is not an attempt of the configured agent, and the id is run with the
                switch off;
`result`        the agent's own outcome with an exception or a refusal (a refusal, context/output limits, a
                timeout without API trouble, a non-zero exit after real work, an infrastructure error after
                the answer was delivered);
`review`        an exception type this rule does not know: read the trial before deciding.

    python -m compare.coding_agents.claude_code.infra <job_dir> [...]
                                                prints one line per trial and the ids of each class

Python 3.8+, standard library only. The Codex rule is `compare/harness/rerun/lib.py:is_infra`.
"""
import glob
import json
import os
import re
import sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from compare.coding_agents.claude_code.trace import ClaudeTrial  # noqa: E402
from compare.harness.rerun.lib import agent_started, delivered_answer  # noqa: E402

# Harbor maps a failed claude run to these by its own output patterns
# (harbor agents/installed/base.py ERROR_PATTERNS), or raises them around the agent phase.
INFRA_TYPES = {
    "ApiRateLimitError", "ApiInternalServerError", "ApiOverloadedError", "ApiConnectionClosedError",
    "ApiResponseStalledError", "NetworkConnectionError", "ApiUsageLimitError",
    "AgentAuthenticationError", "ModelNotFoundError", "ApiProviderResourceNotFoundError",
    "AgentSetupTimeoutError", "EnvironmentStartTimeoutError", "SandboxBuildFailedError",
    "HealthcheckError", "CancelledError",
}
RESULT_TYPES = {"AgentSafetyRefusalError", "ContextWindowExceededError", "OutputTokenExceededError"}
_INFRA_TEXT = re.compile(
    r"\b(429|500|502|503|504|529)\b|overloaded|rate.?limit|too many requests|Internal server error|"
    r"Connection error|Request timed out|ECONNRESET|ETIMEDOUT|socket hang up|fetch failed|"
    r"Connection closed mid-response|stream closed before completion|Response stalled", re.I)


def _result_json(trial_dir):
    p = os.path.join(trial_dir, "result.json")
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def _arm_models():
    """{main model, small model} of the paper's second configuration (second_configuration.json), or None without it."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "second_configuration.json")
    try:
        s = json.load(open(p))
        return {s["main_model_id"], s["small_model"]}
    except (OSError, ValueError, KeyError):
        return None


ARM_MODELS = _arm_models()


def classify(trial_dir, result=None, allowed_models=None):
    """allowed_models: the models that may answer (default: the main and small model of second_configuration.json)."""
    result = result if result is not None else _result_json(trial_dir)
    ex = result.get("exception_info") or {}
    et = ex.get("exception_type")
    msg = ex.get("exception_message") or ""
    ct = ClaudeTrial(trial_dir)
    replies = ct.n_model_replies
    retries = ct.retry_events
    api_err = [e for e in ct.api_errors if _INFRA_TEXT.search(e)]
    r = ct.result_event or {}

    allowed = set(allowed_models) if allowed_models else ARM_MODELS
    other = sorted(set(ct.models_seen) - allowed) if allowed else []
    fallbacks = ct.refusal_fallbacks
    if other or fallbacks:
        return "infra", ("another model answered (%s; %d model_refusal_fallback event(s)): Claude Code switched "
                         "models after a refusal, which the comparison turns off (CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1); "
                         "not an attempt of the configured agent; run again on the same id" % (", ".join(other) or "no other model listed",
                                                                  len(fallbacks)))

    def lost(why):
        # An infrastructure cause ends the attempt only when no answer was delivered before it.
        if delivered:
            return "result", why + "; an answer was delivered, so the attempt counts"
        return "infra", why

    delivered = delivered_answer(trial_dir)
    if not et:
        if r.get("is_error") and (r.get("api_error_status") in (429, 500, 502, 503, 504, 529) or api_err):
            return lost("run ended on an API error (status %s) without an exception" % r.get("api_error_status"))
        if ct.refused:
            return "result", "refusal without an exception: the agent's attempt"
        if not ct.tool_calls:
            return "ok", "no exception, finished without any tool call"
        return "ok", "no exception"
    if et in INFRA_TYPES:
        return lost(et)
    if not agent_started(result):
        return lost("%s before the agent phase began" % et)
    if et == "AgentSafetyRefusalError":
        return "result", "AgentSafetyRefusalError: the agent's attempt"
    if et in RESULT_TYPES:
        return "result", et
    if et == "AgentTimeoutError":
        if replies == 0:
            return lost("timeout before the first model reply")
        if retries or api_err:
            return lost("timeout with %d API retry event(s) / %d API error(s) in the stream" % (
                len(retries), len(api_err)))
        return "result", "timeout without API trouble (counts as the row's timeouts do)"
    if et in ("NonZeroAgentExitCodeError", "UnknownApiError", "RuntimeError"):
        if replies == 0:
            return lost("%s before the first model reply" % et)
        if ct.refused:
            return "result", "%s on a refusal: the agent's attempt" % et
        if api_err or _INFRA_TEXT.search(msg) or (r.get("api_error_status") or 0) >= 429:
            return lost("%s with API errors: %s" % (et, (api_err or [msg])[0][:160]))
        return "result", "%s after %d model replies, no API error" % (et, replies)
    return "review", "unknown exception type %s: %s" % (et, msg[:160])


def task_of(trial_dir):
    return os.path.basename(trial_dir.rstrip("/")).split("__")[0]


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    by = {"infra": [], "other_model": [], "review": []}
    for job in argv[1:]:
        for rj in sorted(glob.glob(os.path.join(job, "*", "result.json"))):
            t = os.path.dirname(rj)
            v, why = classify(t)
            print("  %-12s %-40s %s" % (v, os.path.basename(t)[:40], why))
            if v in by:
                by[v].append(task_of(t))
            if v == "infra" and why.startswith("another model answered"):
                by["other_model"].append(task_of(t))

    def ids(v):
        return (": " + " ".join(sorted(set(by[v])))) if by[v] else ""
    print("infra (run again on the same ids): %d%s" % (len(by["infra"]), ids("infra")))
    print("  of which another model answered (run with the refusal fallback off): %d%s"
          % (len(by["other_model"]), ids("other_model")))
    print("unknown exception type (read each before counting it): %d%s" % (len(by["review"]), ids("review")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
