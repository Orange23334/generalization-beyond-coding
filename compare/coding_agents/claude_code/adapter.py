#!/usr/bin/env python3
"""Adapter for Claude Code (Harbor agent `claude-code`), the coding agent of the paper's second configuration.

The second configuration changes only the agent and the model; tasks, prompts, images, network rules, time
limits and scorers stay those of the Codex runs. Six things do not carry over by themselves, and each has
a function here:

  web     Codex's hosted search is switched by `-c web_search=live|disabled`. Harbor's claude-code
          agent IGNORES an unknown `web_search` kwarg (unknown kwargs are passed to the base agent,
          which drops them), so a closed benchmark would silently run with WebSearch ON. The
          equivalent switch is `--disallowedTools WebSearch,WebFetch`, emitted wherever Codex's search
          is off, and nothing where it is on. WebSearch runs on Anthropic's servers, so the egress
          sidecar cannot stop it: the flag is the control, as web_search=disabled is for Codex.
  host    the allowed host comes from the agent's base URL (`run_stages.py --agent-base-url`, which
          `host_env` puts into Harbor's environment as ANTHROPIC_BASE_URL), else api.anthropic.com; never from
          OPENAI_BASE_URL (a shell holding a judge endpoint would otherwise allow the wrong host).
  key     the paid stage needs ANTHROPIC_API_KEY, not OPENAI_API_KEY.
  env     Harbor forwards some HOST variables into the container (CLAUDE_CODE_MAX_OUTPUT_TOKENS,
          CLAUDE_CODE_OAUTH_TOKEN, CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING, MAX_THINKING_TOKENS,
          CLAUDE_CODE_MAX_TURNS and CLAUDE_CODE_EFFORT_LEVEL as flag fallbacks, AWS_* for Bedrock,
          ANTHROPIC_BASE_URL changes routing), and its registry client calls a bare load_dotenv(),
          which reads any .env on the path above the installed package (for example the home
          directory). Anyone who uses Claude Code on the same machine has such variables. Harbor is
          therefore started from a clean environment: a short list of system variables,
          ANTHROPIC_API_KEY, and PYTHON_DOTENV_DISABLED=1. Everything else reaches the agent only
          through explicit --ae.
  pins    Claude Code version (--ak version=), effort (--ak reasoning_effort -> --effort, and
          CLAUDE_CODE_EFFORT_LEVEL, which takes precedence inside Claude Code; both say the same),
          and the model aliases: haiku -> the small model (Claude Code's own small-model steps:
          WebFetch page processing, Explore subagents), opus and sonnet -> the main model, so no
          built-in step can run on a third model. Scoped --ae env overrides Harbor's own alias
          forcing (persistent < per-exec < scoped).
  refusal When the main model's safety classifier refuses a step, Claude Code 2.1.319 switches the
          rest of the trial to another model (the event is a system message
          `model_refusal_fallback`). This is not `--fallback-model` and happens without it. The
          comparison never answers with another model, so every trial gets
          CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1, the switch 2.1.319 reads for this. A refusal then
          ends the trial as a refusal, which is the agent's attempt and counts (infra.py). Claude
          Code's retry on the SAME model after a refusal (CLAUDE_CODE_DISABLE_REFUSAL_RETRY) stays
          on: it keeps the model.

Python 3.8+, standard library only.
"""
import os
import re
import subprocess
import sys

NAME = "claude-code"                 # Harbor agent name
KEY_ENV = "ANTHROPIC_API_KEY"        # the credential the paid stage needs (never passed with --ae)
DEFAULT_VERSION = "2.1.319"          # the Claude Code version of the paper's second configuration
DEFAULT_EFFORT = "medium"
DEFAULT_MODEL = "anthropic/claude-opus-5-5"
DEFAULT_SMALL_MODEL = "claude-haiku-5-5"
WEB_TOOLS = ("WebSearch", "WebFetch")
SUPPORTS_MCP_CONFIG = True           # `run_stages.py --mcp-config`: an MCP tool server, on web-open benchmarks only
PATCH_MARKER = "/tmp/claude_prompt.txt"   # compare/third_party/harbor, the claude-code prompt patch
REFUSAL_FALLBACK_SWITCH = "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK"   # docstring, 'refusal'

KEEP_ENV = {
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR", "TZ", "HOSTNAME",
    "COLUMNS", "LINES", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
    "CONTAINER_HOST", "CONTAINERS_CONF", "PYTHONPATH", "VIRTUAL_ENV",
}
KEEP_PREFIX = ("LC_", "DOCKER_", "XDG_", "HARBOR_", "UV_")
AGENT_RELEVANT = re.compile(r"^(ANTHROPIC_|CLAUDE_|AWS_|OPENAI_|MAX_THINKING|DISABLE_|MCP_|BASH_|"
                            r"CLOUD_ML|VERTEX|GOOGLE_|AZURE_|DATABRICKS|IS_SANDBOX|ENABLE_)")


def wrote(trial_dir):
    """True if the trial directory holds a Claude Code trace."""
    return os.path.exists(os.path.join(trial_dir, "agent", "claude-code.txt"))


def policy_arm(pol):
    """The coding-agent block `direct_agent_arm` of a run_policy.json, if the benchmark has one."""
    arm = (pol or {}).get("direct_agent_arm")
    return arm if isinstance(arm, dict) else {}


def web_setting(slug, pol, override=None):
    """'live' or 'disabled', with the reason. Fails closed, like the Codex adapter's web_setting."""
    if override:
        return override, "--web %s (explicit)" % override
    arm = policy_arm(pol)
    mode = arm.get("web_mode") if arm.get("web_mode") else (pol or {}).get("web_mode")
    src = "direct_agent_arm.web_mode" if arm.get("web_mode") else "web_mode"
    if mode == "open_web":
        return "live", "%s: %s=open_web" % (slug, src)
    if mode in ("none", "corpus_retrieval"):
        return "disabled", "%s: %s=%s" % (slug, src, mode)
    return "disabled", "%s: %s is %r -- disabling web tools rather than assuming they are allowed" % (
        slug or "the task directory", src, mode)


def policy_tool_hosts(pol, no_policy_tool_hosts):
    if no_policy_tool_hosts:
        return []
    arm = policy_arm(pol)
    if "tool_hosts" in arm:
        return list(arm.get("tool_hosts") or [])
    return list((pol or {}).get("tool_hosts") or [])


def _csv(v):
    return [x.strip() for x in v.split(",") if x.strip()]


def agent_args(model, aks, aes, web, version, small_model, reasoning_effort, base_url):
    """(aks, aes, notes) for harbor run. Exits 2 on a combination that would mislead."""
    notes = []
    if any(v.startswith("web_search=") for v in aks):
        sys.exit("--ak web_search=... is a Codex switch; Harbor's claude-code agent ignores it, so a "
                 "closed row would run with WebSearch ON. Use --web live|disabled (or the policy).")
    dis = [v for v in aks if v.startswith("disallowed_tools=")]
    if web == "disabled":
        if dis:
            have = set(_csv(dis[-1].split("=", 1)[1]))
            missing = [t for t in WEB_TOOLS if t not in have]
            if missing:
                sys.exit("web is closed for this row but --ak %s leaves %s allowed" % (dis[-1], ",".join(missing)))
        else:
            aks.append("disallowed_tools=" + ",".join(WEB_TOOLS))
    elif dis:
        notes.append("web is open for this row; the caller's %s is kept (e.g. WebSearch off on a "
                     "route without hosted search)" % dis[-1])
    for v in aks:
        if v.startswith(("disallowed_tools=", "allowed_tools=", "append_system_prompt=")) and \
                re.search(r"[\s()'\"]", v.split("=", 1)[1]):
            sys.exit("%s: Harbor builds CLI flags without shell quoting; use a comma list without "
                     "spaces, quotes or parentheses" % v)
    if any(v.startswith(("max_turns=", "max_budget_usd=", "fallback_model=")) for v in aks):
        sys.exit("max_turns / max_budget_usd / fallback_model are not part of the paper's setting "
                 "(no turn limit, no budget cap, no fallback model)")
    if version and not any(v.startswith("version=") for v in aks):
        aks.append("version=" + version)
    keys = {v.split("=", 1)[0] for v in aes}
    main_id = model if base_url else model.split("/")[-1]

    def put(k, v):
        if k not in keys:
            aes.append("%s=%s" % (k, v))

    for v in aes:
        if v.startswith(REFUSAL_FALLBACK_SWITCH + "=") and v != REFUSAL_FALLBACK_SWITCH + "=1":
            sys.exit("--ae %s: the comparison never switches to another model after a refusal "
                     "(adapter.py docstring, 'refusal'); leave it at 1" % v)
    put(REFUSAL_FALLBACK_SWITCH, "1")
    if reasoning_effort:
        put("CLAUDE_CODE_EFFORT_LEVEL", reasoning_effort)
    if small_model:
        put("ANTHROPIC_DEFAULT_HAIKU_MODEL", small_model)
    put("ANTHROPIC_DEFAULT_OPUS_MODEL", main_id)
    put("ANTHROPIC_DEFAULT_SONNET_MODEL", main_id)
    for v in aes:
        if re.match(r"^(ANTHROPIC_API_KEY|ANTHROPIC_AUTH_TOKEN|CLAUDE_CODE_OAUTH_TOKEN)=", v):
            sys.exit("pass credentials through the environment, never --ae (job configs record agent env)")
    return aks, aes, notes


def allow_host(base_url):
    from urllib.parse import urlparse
    if base_url:
        return urlparse(base_url).hostname or None, "ANTHROPIC_BASE_URL"
    return "api.anthropic.com", "the official Anthropic API (no ANTHROPIC_BASE_URL)"


def clean_env(base_url=None, environ=None):
    """(env for the harbor process, names of agent-relevant variables dropped)."""
    environ = os.environ if environ is None else environ
    env, dropped = {}, []
    for k, v in environ.items():
        if k in KEEP_ENV or k.startswith(KEEP_PREFIX):
            env[k] = v
        elif AGENT_RELEVANT.match(k) and k != "ANTHROPIC_API_KEY":
            dropped.append(k)
    if environ.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = environ["ANTHROPIC_API_KEY"]
    if base_url:
        env["ANTHROPIC_BASE_URL"] = base_url
    env["PYTHON_DOTENV_DISABLED"] = "1"
    return env, sorted(dropped)


def harbor_python(harbor_cmd):
    """The Python behind a `harbor` executable (its shebang), or None."""
    from shutil import which
    exe = which(harbor_cmd) if os.sep not in harbor_cmd else harbor_cmd
    if not exe or not os.path.exists(exe):
        return None
    try:
        with open(exe, "rb") as fh:
            first = fh.readline().decode("utf-8", "replace").strip()
    except OSError:
        return None
    if first.startswith("#!"):
        parts = first[2:].strip().split()
        if parts and os.path.basename(parts[0]) == "env" and len(parts) > 1:
            return which(parts[1])
        return parts[0] if parts else None
    return None


def check_patch(harbor_cmd, env=None):
    """(ok, message): does the harbor this run will use carry the claude-code prompt patch?"""
    py = harbor_python(harbor_cmd)
    if not py:
        return False, "cannot find the Python behind %r to check the claude-code prompt patch" % harbor_cmd
    code = ("import harbor.agents.installed.claude_code as m, sys; "
            "s = open(m.__file__).read(); print(m.__file__); sys.exit(0 if %r in s else 3)" % PATCH_MARKER)
    p = subprocess.run([py, "-c", code], capture_output=True, text=True, env=env)
    path = (p.stdout or "").strip()
    if p.returncode == 0:
        return True, "claude-code prompt patch present in %s" % path
    if p.returncode == 3:
        return False, ("the claude-code prompt patch is NOT applied to %s: prompts over 131,072 bytes (all of "
                       "OOLONG, four of ELAIPBench) would fail before Claude Code starts. See "
                       "compare/third_party/harbor/README.md." % path)
    return False, "could not import harbor with %s: %s" % (py, (p.stderr or "").strip()[-300:])


# ---- the adapter members run_stages.py calls (thin wrappers over the functions above) ---------------------------
def allowed_hosts(model, base_url=None):
    """(hosts, notes): the Anthropic endpoint only, never OPENAI_BASE_URL."""
    allow, src = allow_host(base_url)
    if allow:
        return [allow], ["agent may reach: %s   (from %s)" % (allow, src)]
    return [], ["could not read a hostname out of --agent-base-url; pass --allow-host"]


def harbor_args(model, effort, version, web_mode, aks=None, aes=None, web_why="", small_model=None,
                base_url=None, **_unused):
    """(aks, aes, notes): the `--ak` and `--ae` values of `harbor run` for Claude Code.

    `aks` / `aes` are the caller's own values. `web_mode` is "live" or "disabled" (the first value
    `web_setting` returns).
    """
    if web_mode not in ("live", "disabled"):
        raise ValueError("web_mode must be 'live' or 'disabled', not %r" % (web_mode,))
    aks, aes = list(aks or []), list(aes or [])
    if effort and not any(v.startswith("reasoning_effort=") for v in aks):
        aks.append("reasoning_effort=%s" % effort)
    aks, aes, notes = agent_args(model, aks, aes, web_mode, version, small_model or DEFAULT_SMALL_MODEL,
                                 effort, base_url)
    head = "claude-code: WebSearch/WebFetch %s (%s)" % ("allowed" if web_mode == "live" else "DISALLOWED", web_why)
    return aks, aes, [head] + notes


def host_env(base_url=None, environ=None):
    """(environment Harbor is started from, notes): the clean environment of the docstring, 'env'."""
    env, dropped = clean_env(base_url, environ)
    note = ("claude-code: Harbor starts from a clean environment (system variables, "
            "ANTHROPIC_API_KEY%s, PYTHON_DOTENV_DISABLED=1)" % (", ANTHROPIC_BASE_URL" if base_url else "")
            + ("; dropped %d agent-relevant variable(s): %s" % (len(dropped), ", ".join(dropped))
               if dropped else ""))
    return env, [note]


def preflight(harbor_cmd="harbor", env=None):
    """(ok, message). Without the prompt patch every prompt over 131,072 bytes fails before Claude Code
    starts, and the others travel by a different route than in the paper's setting."""
    return check_patch(harbor_cmd, env=env)


def read_trial(trial_dir):
    """The answer, the usage and the cost of one trial.

    answer         what the in-container verifier read from /workspace/answer.json
                   (`verifier/detail.json:answer`), or None when no answer file was graded;
    final_message  Claude Code's final message (`trace.ClaudeTrial.final_message`);
    usage          tokens per model, Anthropic convention (input excludes cache reads and writes);
    cost_usd       the paper's cost convention (`cost.trial_cost(...)["paper_usd"]`); `list_usd` beside it.
    """
    import json
    from compare.coding_agents.claude_code import cost as cc_cost
    from compare.coding_agents.claude_code.trace import ClaudeTrial
    ct = ClaudeTrial(trial_dir)
    rec = cc_cost.trial_cost(ct)
    try:
        with open(os.path.join(trial_dir, "verifier", "detail.json"), encoding="utf-8") as fh:
            answer = (json.load(fh) or {}).get("answer")
    except (OSError, ValueError):
        answer = None
    return {
        "agent": NAME,
        "answer": answer,
        "final_message": ct.final_message,
        "usage": {m: e["tokens"] for m, e in rec["models"].items()},
        "cost_usd": rec["paper_usd"],
        "list_usd": rec["list_usd"],
    }


def classify(trial_dir, result=None):
    """("ok" | "infra", reason).

    `infra`    lost to infrastructure before an answer was delivered, or another model answered: the
               configured agent made no attempt, and the instance is run again on the same task id;
    `ok`       everything else: the agent's one attempt, which counts as it is (a refusal included). The
               finer class of `infra.classify` is kept at the start of the reason; `review` (an unknown
               exception type) asks for a reading before the trial is counted.
    """
    from compare.coding_agents.claude_code import infra
    v, why = infra.classify(trial_dir, result)
    if v == "infra":
        return "infra", why
    return "ok", why if v == "ok" else "%s: %s" % (v, why)
