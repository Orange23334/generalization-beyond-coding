"""Adapter for Codex CLI (Harbor agent `codex`), the coding agent of the paper's main configuration.

The paper's setting: Codex CLI 0.149.1, reasoning effort medium, one attempt, the model named by
BACKBONE_MODEL. The members below are what `compare/harness/run_stages.py` and the lost-trial library call;
`compare/coding_agents/README.md` describes them.

web      Codex's `web_search` tool is executed by the model provider, on the provider's servers, so the
         egress sidecar of the container never sees it. A task with a correctly closed container can
         still have an agent that searches the open web. The control is therefore the flag
         `-c web_search=live|disabled`, which Harbor exposes as `--ak web_search=`. It is derived from
         the benchmark's run policy and fails closed.
model    Harbor's Codex agent pins the provider `openai` and sends only the last path segment of the
         model id. Against an OpenAI-compatible endpoint that is not api.openai.com, pass a Codex
         provider file with `--ak config=<file>` (see `provider.example.toml` in this folder).
effort   Harbor's Codex agent defaults to `high`; the paper's setting is `medium`. A provider file that
         sets `model_reasoning_effort` overrides the flag.
"""
import json
import os

from compare import paths
from compare.harness.rerun import lib as rerun_lib

NAME = "codex"                       # Harbor agent name
KEY_ENV = "OPENAI_API_KEY"           # the credential the paid stage needs (never passed with --ae)
DEFAULT_VERSION = "0.149.1"          # the Codex CLI version of the paper; without a pin Harbor installs @latest
DEFAULT_EFFORT = "medium"
DEFAULT_MODEL = "openai/" + paths.BACKBONE_MODEL


def wrote(trial_dir):
    """True if the trial directory holds a Codex trace."""
    return os.path.exists(os.path.join(trial_dir, "agent", "codex.txt"))


def web_setting(slug, pol, override=None):
    """What `-c web_search=` must be, from the benchmark's own web_mode: ("live" | "disabled", reason).

    The container's allowlist does not constrain this, because the provider executes the search. A
    recorded run under `web_mode: none` shows the agent searching the literal text of the problem,
    which is looking up the answer, not solving the task.

    Fails closed. No policy, no web_mode, or an unrecognised one all disable search. A benchmark whose
    network rule cannot be established is not thereby an open-web benchmark, and the cost of being
    wrong is asymmetric: a needlessly closed run is a re-run, a needlessly open one is a number that
    cannot be trusted and may not be distinguishable from a real result.
    """
    if override:
        return override, f"--web {override} (explicit)"
    mode = (pol or {}).get("web_mode")
    if mode == "open_web":
        return "live", f"{slug}: web_mode=open_web"
    if mode in ("none", "corpus_retrieval"):
        return "disabled", f"{slug}: web_mode={mode}"
    where = slug or "the task directory"
    return "disabled", (f"{where}: web_mode is {mode!r} -- disabling search rather than "
                        f"assuming it is allowed")


def policy_tool_hosts(pol, no_policy_tool_hosts):
    """Hosts of record services that the run policy lets both agents reach."""
    return [] if no_policy_tool_hosts else (pol or {}).get("tool_hosts") or []


def allowed_hosts(model, base_url=None):
    """(hosts, notes): the model host for `--allow-agent-host`, derived instead of asked for.

    Most tasks run the agent under an allowlist, so a missing or mistyped host means the agent cannot
    reach its own model and the run ends with `stream disconnected before completion`, which reads as
    a network outage. The host name is already in OPENAI_BASE_URL.
    """
    from urllib.parse import urlparse
    notes = []
    base = base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL") or ""
    allow = urlparse(base).hostname or None
    src = "OPENAI_BASE_URL"
    if not allow:
        # No base URL means the provider's own endpoint, which the allowlist would otherwise block
        # like anything else, with the same misleading symptom.
        allow = {"openai": "api.openai.com", "anthropic": "api.anthropic.com"}.get(
            str(model).split("/")[0], None)
        src = f"the default endpoint for {str(model).split('/')[0]}"
        if base:
            notes.append(f"could not read a hostname out of OPENAI_BASE_URL={base!r}")
    if allow:
        notes.append(f"agent may reach: {allow}   (from {src})")
    else:
        notes.append("no endpoint host could be determined; pass --allow-host yourself, or the "
                     "agent will not reach its model")
    return ([allow] if allow else []), notes


def harbor_args(model, effort, version, web_mode, aks=None, aes=None, web_why="", **_unused):
    """(aks, aes, notes): the `--ak` and `--ae` values of `harbor run` for Codex.

    `aks` / `aes` are the caller's own values; a value the caller already set is never overridden.
    `web_mode` is "live" or "disabled" (the first value `web_setting` returns).
    """
    if web_mode not in ("live", "disabled"):
        raise ValueError(f"web_mode must be 'live' or 'disabled', not {web_mode!r}")
    aks, aes, notes = list(aks or []), list(aes or []), []
    # Only supply the default when the caller has not set it, either as an --ak or inside a Codex
    # config.toml handed over the same way.
    if effort and not any(v.startswith("reasoning_effort=") for v in aks):
        aks.append(f"reasoning_effort={effort}")
    if not any(v.startswith("web_search=") for v in aks):
        aks.append(f"web_search={web_mode}")
        notes.append(f"web_search={web_mode} ({web_why})")
    if version and not any(v.startswith("version=") for v in aks):
        aks.append("version=" + version)
    return aks, aes, notes


def host_env(base_url=None, environ=None):
    """(environment Harbor is started from, notes). None = inherit the caller's environment."""
    return None, []


def preflight(harbor_cmd="harbor", env=None):
    """(ok, message). Codex needs no check of the Harbor installation before the paid stage.

    Prompts over about 125 KB need the patch `compare/third_party/harbor/` describes; shorter prompts
    travel the same way with or without it.
    """
    return True, ""


def _load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def final_message(trial_dir):
    """Text of the last `agent_message` item Codex completed (agent/codex.txt), or None."""
    last = None
    p = os.path.join(trial_dir, "agent", "codex.txt")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"agent_message"' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            it = d.get("item") or {}
            if d.get("type") == "item.completed" and it.get("type") == "agent_message":
                last = it.get("text")
    return last


def read_trial(trial_dir):
    """The answer, the usage and the cost of one trial.

    answer         what the in-container verifier read from /workspace/answer.json
                   (`verifier/detail.json:answer`), or None when no answer file was graded;
    final_message  the agent's last message, for scoring rules of the form "answer file, else final
                   message";
    usage          Harbor's token counts for the trial (cached input is part of input);
    cost_usd       the tariff of the paper's cost column (`compare.harness.rerun.lib.trial_cost`).
    """
    result = _load(os.path.join(trial_dir, "result.json")) or {}
    detail = _load(os.path.join(trial_dir, "verifier", "detail.json")) or {}
    ar = result.get("agent_result") or {}
    return {
        "agent": NAME,
        "answer": detail.get("answer"),
        "final_message": final_message(trial_dir),
        "usage": {"input_tokens": ar.get("n_input_tokens"), "cached_input_tokens": ar.get("n_cache_tokens"),
                  "output_tokens": ar.get("n_output_tokens")},
        "cost_usd": rerun_lib.trial_cost(ar),
    }


def classify(trial_dir, result=None):
    """("ok" | "infra", reason). `infra` = lost to infrastructure before an answer was delivered: the
    attempt never happened, and the instance is run again on the same task id.

    The rule is `compare.harness.rerun.lib.is_infra`. Every other trial is the agent's one attempt and
    counts as it is, a refusal or a give-up included.
    """
    result = result if result is not None else (_load(os.path.join(trial_dir, "result.json")) or {})
    if rerun_lib.is_infra(result, trial_dir):
        return "infra", (result.get("exception_info") or {}).get("exception_type")
    return "ok", (result.get("exception_info") or {}).get("exception_type") or "no exception"
