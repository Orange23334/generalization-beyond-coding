#!/usr/bin/env python3
"""Run a coding agent on a task set through Harbor: ten named stages, in order, each one recorded.

A person who types `harbor run` and reads the mean reward cannot see whether the run was worth
anything. The stages around the run are the checks that decide it: before the run, that the tasks
are the reviewed ones, that staged data reaches the container, that a correct answer scores 1.0 and
an empty one 0.0, and that the agent can reach its model from inside the egress sidecar; after it,
that the agent acted, that the grader graded, and the benchmark's own headline metric. Six of the
stages are Harbor's own commands; the others are scripts of this folder.

    python -m compare.harness.run_stages --tasks $COMPARE_WORK/tasks/scitab --agent codex
    python -m compare.harness.run_stages --tasks ... --only manifest,delivery,oracle,nop   # cost nothing, run first
    python -m compare.harness.run_stages --job $COMPARE_WORK/jobs/<job>           # only the stages after a run
    python -m compare.harness.run_stages --tasks ... --agent claude-code --only preflight,run

Everything that depends on the coding agent (version pin, effort, the web switch, the allowed model
host, the environment Harbor starts from, the credential) comes from the agent's adapter in
`compare/coding_agents/<agent>/adapter.py`. Jobs are written to `$COMPARE_WORK/jobs`.
"""
import argparse, glob, json, os, re, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from compare import coding_agents, paths  # noqa: E402

HARBOR = os.environ.get("HARBOR", "harbor")


# What each stage actually did, printed as a ledger at the end. `allow_fail=True` is right for a
# stage whose failure should not stop the run, but without the ledger "the stage could not start"
# and "the stage ran and found nothing wrong" produce the same output, which is nothing.
LEDGER = []


# Anything that looks like a credential, in the form these commands carry them. The echo below is
# useful, because it is how a stage is reproduced by hand, but judge credentials arrive as
# `--ve OPENAI_API_KEY=...` and the whole command line is echoed.
_SECRET_RX = re.compile(
    r"((?:API_KEY|TOKEN|SECRET|PASSWORD)[=:]\s*)(\S+)|(\bdapi[0-9a-f]{16,}\b)"
    r"|(\bsk-[A-Za-z0-9_-]{16,}\b)|(\bhf_[A-Za-z0-9]{16,}\b)",
    re.I)


def _redact(cmd):
    def sub(m):
        if m.group(1):
            return m.group(1) + "<redacted>"
        return "<redacted>"
    return _SECRET_RX.sub(sub, cmd)


def sh(cmd, allow_fail=False, stage=None, env=None):
    # `env` is None (inherit) unless the agent's adapter asks for a clean environment (host_env).
    print(f"\n$ {_redact(cmd)}\n", flush=True)
    r = subprocess.run(cmd, shell=True, env=env)
    if stage:
        LEDGER.append((stage, r.returncode))
    if r.returncode and not allow_fail:
        print(f"\nstage failed (exit {r.returncode}). Nothing after this ran.", file=sys.stderr)
        sys.exit(r.returncode)
    if r.returncode and allow_fail:
        print(f"  [{stage or 'stage'}] exited {r.returncode} — it did NOT run clean, it was "
              f"allowed to fail. See the ledger at the end.")
    return r.returncode


def _has_oracle(tasks):
    """Does this benchmark ship a real oracle, or the emitter's explicit placeholder?

    emit_tasks writes a solve.sh that says so and exits 1 when the final fields cannot be derived
    from the stored gold. Grading that as `oracle scored 0.0, the TASK is broken` would be a false
    alarm on every such benchmark.
    """
    for s in sorted(glob.glob(f"{tasks}/*/solution/solve.sh")) or [f"{tasks}/solution/solve.sh"]:
        try:
            return "no oracle for this task" not in open(s, errors="ignore").read()
        except OSError:
            return True
    return True


def _grade_gate(name, rc, tasks):
    """Grade `oracle` / `nop` on the REWARDS they produced, not on harbor's exit code.

    Harbor exits 0 when it ran successfully, INCLUDING when every trial inside it errored, so
    recording its return code would make both gates report `ok` for a task whose verifier cannot
    even import its dependencies.

    `nop` could never catch that on rewards alone: its rule is "must be 0.0" and a verifier that
    crashes also yields 0.0. So a crashed trial has to be read as a failure of the GATE, not as a
    zero: n_errors is checked first, for both.

    An oracle below 1.0 is NOT automatically a broken task. Two legitimate cases: the benchmark
    ships no oracle at all, and the benchmark is scored by an LLM judge that does not hand its own
    reference a perfect mark. Both are reported as what they are rather than as breakage.
    """
    job = _latest_job()
    if job is None:
        return "no job written"
    try:
        stats = json.load(open(f"{job}/result.json"))["stats"]
    except Exception as e:
        return f"unreadable result.json ({type(e).__name__})"

    evals = list((stats.get("evals") or {}).values())
    if not evals:
        return "no evals in result.json"
    n_err = sum(int(e.get("n_errors") or 0) for e in evals)
    if n_err:
        exc = sorted({k for e in evals for k in (e.get("exception_stats") or {})})
        return f"{n_err} trial(s) errored: {', '.join(exc) or 'unknown'}"

    means = [m.get("mean") for e in evals for m in (e.get("metrics") or []) if "mean" in m]
    if not means:
        return "no mean reported"
    got = sum(means) / len(means)

    if name == "nop":
        # Floating point: a scorer that returns exactly zero can still average to 5e-17.
        return rc if got <= 1e-9 else \
            f"nop scored {got:.4f}, not 0.0 - the task is passable without doing the work"

    if got >= 1.0 - 1e-9:
        return rc
    if not _has_oracle(tasks):
        return "no oracle shipped (solve.sh declines) - task validity NOT proven here"
    if got <= 1e-9:
        return f"oracle scored {got:.4f} with an oracle present - the TASK is broken, not the agent"
    return (f"oracle scored {got:.4f}, not 1.0 - check whether this benchmark's oracle CAN "
            f"reach 1.0 (an LLM judge does not give its own reference a perfect mark)")


def _latest_job():
    jobs = [d for d in glob.glob(f"{paths.JOBS}/*") if os.path.isdir(d)]
    return max(jobs, key=os.path.getmtime) if jobs else None


def ours(script, arg, stage):
    """One of this folder's scripts. Asserted to exist, so that a renamed script cannot go missing in silence."""
    path = f"{HERE}/{script}"
    if not os.path.exists(path):
        print(f"  {script} is not in {HERE} — this stage cannot run. It has NOT been checked.")
        LEDGER.append((stage, "missing script"))
        return 1
    return sh(f"{sys.executable} {shlex.quote(path)} {shlex.quote(arg)}",
              allow_fail=True, stage=stage)


def newest_job(root):
    js = sorted(glob.glob(f"{root}/jobs/*/"))
    return js[-1] if js else None


# `pays` is not a detail. Four of these stages run a language model (`check`, `run`, `usable` and
# `analyze`), and `check` and `analyze` run Claude Code (Harbor's own judge) whatever the agent under
# test is, so they need ANTHROPIC_API_KEY and they bill separately. The credential of the `run` stage
# is the adapter's KEY_ENV.
STAGES = [
    # name        what it answers                                                pays  needs
    ("manifest",  "do the tasks on disk match the digests in dataset.toml",      False, None),
    ("check",     "is the task well-formed, is its instruction sufficient",       True, "ANTHROPIC_API_KEY"),
    ("delivery",  "does data the task stages actually reach the container",       False, None),
    ("oracle",    "can a correct answer score 1.0 (else the TASK is broken)",    False, None),
    ("nop",       "is the task passable without doing the work (must be 0.0)",   False, None),
    ("preflight", "can the agent reach its model from inside the allowlist sidecar", False, None),
    ("run",       "the agent attempt itself",                                    True,  "OPENAI_API_KEY"),
    ("usable",    "did the agent act, did the sandbox work, did the grader grade", True, "OPENAI_API_KEY for the judge"),
    ("analyze",   "did it solve or hack, was the instruction sufficient",         True, "ANTHROPIC_API_KEY"),
    ("aggregate", "the benchmark's own headline metric, and the web scan",       False, None),
]


def report():
    """Print the ledger and return the process exit code.

    The exit code is the point: a sequence in which stages failed must not exit clean while the
    ledger says in words that they failed.
    """
    bad = [(n, rc) for n, rc in LEDGER if rc != 0]
    if LEDGER:
        print(f"\n{'='*72}\nstage ledger — what actually ran\n{'='*72}")
        for n, rc in LEDGER:
            print(f"  {n:12} {'ok' if rc == 0 else rc}")
    if bad:
        print(f"\n  {len(bad)} stage(s) did not run clean. A run is not validated by the stages "
              f"that were skipped.")

    print(f"\n{'='*72}")
    print("Two Harbor commands worth knowing that are not stages, because they are what you reach")
    print("for when something went wrong rather than part of a run:")
    print("  harbor job regrade <job>   re-score every trial with a new verifier, WITHOUT paying")
    print("                             for the agent again -- use it after fixing an evaluator")
    print("  harbor job resume  <job>   continue a job that was interrupted; by default it runs again only")
    print("                             the trials that were cancelled before they finished (pass no")
    print("                             --filter-error-type that names an error of the agent's own attempt:")
    print("                             each instance gets one attempt)")
    return 1 if bad else 0


def report_and_exit(code):
    report()
    sys.exit(code)


def _policy_for_tasks(tasks_dir):
    """(slug, policy dict) for an emitted task directory, or (None, None).

    The policy is the benchmark folder's run_policy.json (`compare.paths.benchmark_dir`).
    """
    if not tasks_dir:
        return None, None
    for t in sorted(glob.glob(f"{tasks_dir}/*/")) + [tasks_dir + "/"]:
        mp = f"{t}/tests/meta.json"
        if not os.path.exists(mp):
            continue
        try:
            slug = json.load(open(mp))["benchmark"]
        except Exception:
            return None, None
        pol = str(paths.benchmark_dir(slug) / "run_policy.json")
        if os.path.exists(pol):
            try:
                return slug, json.load(open(pol))
            except Exception:
                return slug, None
        return slug, None
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", help="a task directory, or a directory of tasks")
    ap.add_argument("--job", help="an existing job directory; runs only the after-the-fact stages")
    ap.add_argument("--agent", default="codex",
                    help="the coding agent: a Harbor agent name that has an adapter in compare/coding_agents "
                         f"({', '.join(coding_agents.names())})")
    ap.add_argument("--model", default=None,
                    help="model id passed to `harbor run --model` (default: the adapter's DEFAULT_MODEL; for "
                         "codex that is openai/$BACKBONE_MODEL)")
    ap.add_argument("--allow-host", default=None,
                    help="hostname the agent may reach. Derived from OPENAI_BASE_URL when not "
                         "given; pass it only to override.")
    # ADDED to the derived endpoint host and the policy's tool_hosts, never instead of them: a tool
    # served from the Docker bridge to an otherwise closed task needs the bridge address AND the
    # model's host, and --allow-host REPLACES the model's host.
    ap.add_argument("--extra-allow-host", action="append", default=[], metavar="HOST",
                    help="one more host or IPv4 address the agent may reach. Repeatable.")
    # Leaves the agent with the model endpoint (and any --extra-allow-host) only, for a run whose
    # setting has no tool hosts (for example the coding-agent setting of Biomni-Eval1).
    ap.add_argument("--no-policy-tool-hosts", action="store_true",
                    help="do not add the benchmark policy's tool_hosts to the agent allowlist")
    ap.add_argument("--concurrent", type=int, default=4)
    # A benchmark's own corpus, mounted read-only. Harbor's `run` takes `--mounts` (a JSON array in
    # Docker Compose volume format). A benchmark whose official setting hands the solver a corpus
    # that is too large to copy into every task (Biomni-Eval1's data lake is 15 GB) is run with the
    # corpus mounted. Read-only is not optional: the corpus is shared by every concurrent trial, and
    # a writable mount would let one trial's agent edit what the next one reads.
    ap.add_argument("--mount-ro", action="append", default=[], metavar="HOST:CONTAINER",
                    help="bind-mount HOST at CONTAINER, read-only, in the agent's container. "
                         "Repeatable. Passed to `harbor run --mounts`.")
    ap.add_argument("-k", "--attempts", default="1",
                    help="attempts per trial. `1` (the default) or `policy` to take the "
                         "benchmark's own k from run_policy.json. pass@1 is a deliberate choice "
                         "here, not an oversight: one attempt per instance is what the paper's "
                         "numbers were measured at, and raising it silently would make new numbers "
                         "incomparable with them.")
    ap.add_argument("--only", default=None, help="comma-separated stage names")
    ap.add_argument("--reasoning-effort", default="medium",
                    help="Reasoning effort for the agent. Harbor's Codex adapter defaults this to "
                         "`high`; medium is the default here because high is a different operating "
                         "point, not a free upgrade -- it changes cost, latency and the score, so "
                         "runs at different efforts are not comparable to each other. Pass through "
                         "as --ak reasoning_effort=<v> to override, or set model_reasoning_effort "
                         "in a Codex config.toml, which Harbor lets win over its own flag.")
    ap.add_argument("--ak", action="append", default=[],
                    help="AGENT kwarg passed to `harbor run --ak`, e.g. "
                         "--ak config=/path/provider.toml. Needed for Codex against an endpoint that is "
                         "not api.openai.com: Harbor's Codex agent pins provider=openai and only overrides "
                         "its base URL, which does not connect to every OpenAI-compatible gateway; "
                         "a config.toml with an explicit [model_providers.*] block does "
                         "(compare/coding_agents/codex/provider.example.toml).")
    ap.add_argument("--ve", action="append", default=[],
                    help="VERIFIER environment, e.g. --ve RARE_DISEASE_JUDGE_MODEL=...")
    # The options below default to nothing, so an invocation that does not name them renders the
    # `harbor run` command of the adapter's defaults.
    ap.add_argument("--web", choices=("live", "disabled"), default=None,
                    help="override the web setting derived from run_policy.json (codex: web_search=; "
                         "claude-code: WebSearch/WebFetch allowed or disallowed)")
    ap.add_argument("--mcp-config", action="append", default=[], metavar="PATH",
                    help="an MCP config file passed to `harbor run --mcp-config` (repeatable); claude-code only, "
                         "and only on a benchmark whose web tools are on")
    ap.add_argument("--ae", action="append", default=[],
                    help="AGENT environment passed to `harbor run --ae`, e.g. --ae KEY=VALUE")
    ap.add_argument("--agent-version", "--claude-code-version", dest="agent_version", default=None,
                    help="version of the agent's CLI to install in the container (default: the adapter's "
                         "DEFAULT_VERSION, the paper's version)")
    ap.add_argument("--small-model", default=None,
                    help="claude-code only: model for Claude Code's own small-model steps "
                         "(ANTHROPIC_DEFAULT_HAIKU_MODEL; default claude-haiku-5-5)")
    ap.add_argument("--agent-base-url", "--anthropic-base-url", dest="agent_base_url", default=None,
                    help="the endpoint the agent is routed to. claude-code: an Anthropic-format endpoint (e.g. a "
                         "local meter); without it the official API is used and any ANTHROPIC_BASE_URL in the "
                         "shell is dropped with the rest of the environment. codex: used only to derive the "
                         "allowed host (Codex reads its endpoint from OPENAI_BASE_URL or the provider file).")
    ap.add_argument("--docker-buildkit", choices=("0", "1"), default=None,
                    help="set DOCKER_BUILDKIT for the Docker builds Harbor starts (default: leave the "
                         "environment as it is). With BuildKit the base image lives only in the build "
                         "cache, so a long run pulls it again and again and can hit a registry's limit "
                         "on anonymous pulls; the legacy builder (0) keeps the base image but is slower "
                         "and is not available on every Docker installation.")
    a = ap.parse_args()

    want = set(a.only.split(",")) if a.only else {n for n, _, _, _ in STAGES}
    root = str(paths.WORK)
    if a.docker_buildkit is not None:
        os.environ["DOCKER_BUILDKIT"] = a.docker_buildkit
    ve = " ".join(f"--ve {shlex.quote(v)}" for v in a.ve)
    jobs_flag = f"--jobs-dir {shlex.quote(str(paths.JOBS))}"
    adapter = coding_agents.get(a.agent)
    if adapter is None and want & {"preflight", "run"}:
        print(f"  no adapter for --agent {a.agent!r} (known: {', '.join(coding_agents.names())}). The web "
              f"switch, the allowed host and the version pin of an agent are decided by its adapter; "
              f"compare/coding_agents/README.md says how to add one.")
        sys.exit(2)
    model = a.model or (adapter.DEFAULT_MODEL if adapter is not None else None)
    aks, aes = list(a.ak), list(a.ae)
    _slug, _pol = _policy_for_tasks(a.tasks)
    _ws = None
    if adapter is not None:
        # The adapter supplies its defaults (effort, version pin, the web switch derived from the run
        # policy) only where the caller has not set them.
        _ws, _why = adapter.web_setting(_slug, _pol, a.web)
        aks, aes, _notes = adapter.harbor_args(
            model, a.reasoning_effort, a.agent_version or adapter.DEFAULT_VERSION, _ws,
            aks=aks, aes=aes, web_why=_why, small_model=a.small_model, base_url=a.agent_base_url)
        for _n in _notes:
            print(f"  [web] {_n}")
    if a.mcp_config:
        if not getattr(adapter, "SUPPORTS_MCP_CONFIG", False):
            print("  --mcp-config is for --agent claude-code (an MCP tool server for the agent)"); sys.exit(2)
        if _ws != "live":
            # an MCP search tool is a web tool: never on a benchmark whose web tools are off
            print("  --mcp-config on a benchmark whose web tools are off: refused"); sys.exit(2)
        for _p in a.mcp_config:
            if not os.path.isfile(_p):
                print(f"  --mcp-config file does not exist: {_p}"); sys.exit(2)
            print(f"  [mcp] {os.path.abspath(_p)}")
    ak = " ".join(f"--ak {shlex.quote(v)}" for v in aks)
    ae = " ".join(f"--ae {shlex.quote(v)}" for v in aes)
    # pass@1 unless asked otherwise. `run_policy.json` records each benchmark's own `k` (how many
    # attempts the number it reports allows) and nothing reads it by default, on purpose: the
    # paper's results are measured at one attempt. `--attempts policy` opts in per run.
    k = 1
    if str(a.attempts) == "policy" and a.tasks:
        # `--attempts policy` is an explicit opt-in on a PAID stage: the caller asked for this
        # benchmark's own k. A path that fails to find one must not fall through to k=1 in silence:
        # k=1 is the default, not this benchmark's protocol, and the difference cannot be
        # reconstructed from the output afterwards.
        import json as _json
        why = None
        for t in sorted(glob.glob(f"{a.tasks}/*/")) + [a.tasks + "/"]:
            mp = f"{t}/tests/meta.json"
            if os.path.exists(mp):
                try:
                    slug = _json.load(open(mp))["benchmark"]
                    pol = str(paths.benchmark_dir(slug) / "run_policy.json")
                    if os.path.exists(pol):
                        k = int(_json.load(open(pol)).get("k") or 1)
                        print(f"  --attempts policy: {slug}'s run_policy.json says k={k}")
                    else:
                        why = f"no run_policy.json for {slug} under {paths.BENCHMARKS}"
                except Exception as e:
                    why = f"{mp} unreadable ({type(e).__name__})"
                break
        else:
            why = (f"no tests/meta.json under {a.tasks} — the task does not say which benchmark "
                   f"it is, so its policy cannot be looked up")
        if why:
            print(f"\n  --attempts policy asked for this benchmark's k and could not get it:\n"
                  f"     {why}\n"
                  f"  Refusing to run the paid stage at k=1 by default. Pass --attempts 1 if that "
                  f"is what you want.", file=sys.stderr)
            return 2
    else:
        k = int(a.attempts)
    kflag = f"-k {k}" if k > 1 else ""
    # Derived, not asked for. Most tasks run the agent under an allowlist, so a missing or
    # mistyped host means the agent cannot reach its own model and the run ends with
    # `stream disconnected before completion`, which reads as a network outage. The adapter reads
    # the host name out of the agent's base URL, or names the provider's own endpoint.
    allow = a.allow_host
    if not allow and adapter is not None:
        _hosts, _notes = adapter.allowed_hosts(model, a.agent_base_url)
        allow = _hosts[0] if _hosts else None
        for _n in _notes:
            print(f"  {_n}")
    hosts = [allow] if allow else []
    # A benchmark may name services the tools of its SOTA agent call, so that both sides run under
    # the same rule. The SOTA agent gets exactly this list through compare/metering/egress_proxy.py;
    # a capability granted to one side and not the other is not a difference the benchmark measures.
    # These are record services (a protein entry, a compound's properties), never search engines
    # or page fetchers, so the web switch stays off beside them.
    _policy_hosts = adapter.policy_tool_hosts(_pol, a.no_policy_tool_hosts) if adapter is not None else []
    for h in _policy_hosts:
        if h not in hosts:
            hosts.append(h)
    for h in a.extra_allow_host:
        if h not in hosts:
            hosts.append(h)
    if len(hosts) > 1:
        print(f"  agent may also reach {len(hosts) - 1} tool host(s) of the SOTA agent: "
              f"{', '.join(hosts[1:])}")
        print(f"  give the SOTA agent the SAME list:  egress_proxy.py "
              f"{' '.join('--allow ' + h for h in hosts)}")
    host = " ".join(f"--allow-agent-host {shlex.quote(h)}" for h in hosts)
    host_environ, _notes = adapter.host_env(a.agent_base_url) if adapter is not None else (None, [])
    for _n in _notes:
        print(f"  [env] {_n}")

    print("stages:", ", ".join(n for n, _, _, _ in STAGES if n in want))
    for name, what, paid, needs in STAGES:
        if name not in want:
            continue
        if name == "run" and adapter is not None:
            needs = adapter.KEY_ENV
        tag = "" if not paid else f"   (pays; needs {needs})"
        print(f"\n{'='*72}\n{name} — {what}{tag or '   (free)'}\n{'='*72}")
        if needs and needs.endswith("_KEY") and not os.environ.get(needs):
            print(f"  {needs} is not set. Skipping rather than failing with a shell transcript.")
            continue

        if name == "manifest" and a.tasks:
            # `harbor sync` resolves each task by NAME against the registry, so for tasks that
            # were never published it reports `skipped` and updates nothing. `harbor add <path>`
            # DOES recompute the digests, so re-adding and seeing whether anything changed is the
            # check.
            man = a.tasks if os.path.exists(f"{a.tasks}/dataset.toml") else os.path.dirname(a.tasks)
            if not os.path.exists(f"{man}/dataset.toml"):
                print("  no dataset.toml; skipped")
            else:
                # `harbor add` recomputes digests by WRITING them, so this check would mutate the
                # thing it checks: a changed task would trip it once and read clean ever after.
                # Compare, then put the manifest back; refreshing it is an explicit act.
                before = open(f"{man}/dataset.toml").read()
                sh(f"cd {shlex.quote(man)} && {HARBOR} add "
                   + " ".join(shlex.quote(os.path.relpath(d, man))
                              for d in sorted(glob.glob(f"{a.tasks}/*/"))
                              if os.path.exists(f"{d}/task.toml")) + " >/dev/null 2>&1",
                   allow_fail=True)
                after = open(f"{man}/dataset.toml").read()
                if before != after:
                    open(f"{man}/dataset.toml", "w").write(before)
                if before == after:
                    print("  every task matches its recorded digest")
                    LEDGER.append(("manifest", 0))
                else:
                    # A run whose tasks are not the recorded ones must not finish with a clean
                    # summary: the mismatch goes into the ledger and stops the run.
                    print("  DIGESTS CHANGED — a task on disk is not what the manifest recorded.")
                    print("  `git diff` the manifest to see which, and decide whether that was")
                    print("  intended before running anything against it.")
                    print("  The manifest was NOT updated -- re-emit, or `harbor add` the tasks")
                    print("  yourself, so that refreshing a digest stays a deliberate act.")
                    print("  Nothing after this ran: a result from tasks the manifest does not")
                    print("  describe cannot be tied to what was reviewed. Re-emit, or re-add the")
                    print("  tasks to refresh the digests, then start again.")
                    LEDGER.append(("manifest", "DIGESTS CHANGED"))
                    report_and_exit(1)

        elif name == "check" and a.tasks:
            # Harbor's own task rubric. `oracle` and `nop` between them prove a task is scorable
            # and not free; neither notices a task whose input the agent cannot see.
            sh(f"{HARBOR} check {shlex.quote(a.tasks)}", allow_fail=True, stage="check")

        elif name == "delivery" and a.tasks:
            # Runs BEFORE oracle because an oracle pass says nothing about this. The oracle's
            # solve.sh writes the gold answer without opening the staged data, so it scores 1.0 with
            # the data absent, and the graded run then writes a well-formed 0.0 that looks exactly
            # like the model being wrong.
            rc = ours("check_delivery.py", a.tasks, "delivery")
            if rc:
                print("\n  staged data does not reach the container. Re-emit these tasks before "
                      "running: a score from them is not a measurement of the agent.")

        elif name in ("oracle", "nop") and a.tasks:
            rc = sh(f"{HARBOR} run --path {shlex.quote(a.tasks)} --agent {name} --env docker "
                    f"--n-concurrent {a.concurrent} {jobs_flag} {ve}", allow_fail=True, stage=None)
            LEDGER.append((name, _grade_gate(name, rc, a.tasks)))

        elif name == "preflight" and a.tasks:
            # `oracle` and `nop` run under the same allowlist and neither resolves a hostname, so
            # a host whose DNS fails inside the sidecar passes both and then ends every paid trial
            # one at a time.
            tomls = glob.glob(f"{a.tasks}/**/task.toml", recursive=True) or \
                    glob.glob(f"{a.tasks}/task.toml")
            needs = [t for t in tomls
                     if "allowlist" in open(t, errors="ignore").read()]
            if not tomls:
                print("  no task.toml under --tasks; nothing to check")
            elif not needs:
                print(f"  {len(tomls)} task(s), none declare `allowlist` — the sidecar is never "
                      f"built, so this cannot bite. Skipped.")
            elif not allow:
                print("  no endpoint host could be determined, so there is nothing to probe. "
                      "The paid run would not know what to allow either.")
            else:
                print(f"  {len(needs)} of {len(tomls)} task(s) declare `allowlist`")
                # Fail CLOSED, and the reason is TIME, not money. A trial that cannot reach its
                # model ends before any token is spent, but it spends about half a minute of
                # container setup and teardown, and a full evaluation set is hundreds to thousands
                # of instances: hours of wall clock on a run that was never going to produce a
                # number. The check takes seconds.
                #
                # Exit 1 is the verdict "this endpoint is unreachable from the sidecar"; exit 2
                # means the check itself could not run (no Docker, no sidecar image), which is not
                # a verdict and must not masquerade as a passing one.
                rc = subprocess.run(
                    f"OPENAI_BASE_URL={shlex.quote(os.environ.get('OPENAI_BASE_URL', ''))} "
                    f"bash {shlex.quote(HERE)}/preflight_allowlist.sh {shlex.quote(allow)}",
                    shell=True).returncode
                LEDGER.append(("preflight", rc))
                if rc == 1:
                    print("\n  STOPPING. Every trial would fail before the model is called. That "
                          "costs no tokens, but it costs container setup time for each: on a full set "
                          "that is hours of wall clock for a run that cannot produce a number.")
                    print("  Fix the host's Docker DNS or the endpoint name, or run these "
                          "tasks at network_mode = public and say so in the write-up.")
                    print("  To run anyway, name the stages you want: "
                          "--only manifest,check,oracle,nop,run")
                    return rc
                if rc:
                    print(f"\n  the preflight could not run (exit {rc}); this is NOT a pass. "
                          f"Nothing has been checked about your endpoint.")

        elif name == "run" and a.tasks:
            # An explicit --job-name, and not because the default is ugly. Harbor's default job
            # name is the timestamp of job construction, and the job config is written without
            # fields that equal their default, so the name is dropped whenever the write lands in
            # the same second. `harbor job resume` then generates a new name, opens a NEW job
            # directory and re-runs every trial, paying for the whole job twice. Naming the job
            # after the tasks makes the value differ from any default, so it survives the dump.
            jn = f"{os.path.basename(a.tasks.rstrip('/')) or 'run'}__{time.strftime('%Y-%m-%d__%H-%M-%S')}"
            mflag = ""
            if a.mount_ro:
                vols = []
                for m in a.mount_ro:
                    src, _, tgt = m.partition(":")
                    if not src or not tgt:
                        print(f"  --mount-ro {m!r} is not HOST:CONTAINER"); sys.exit(2)
                    src = os.path.abspath(os.path.expanduser(src))
                    if not os.path.exists(src):
                        print(f"  --mount-ro source does not exist: {src}"); sys.exit(2)
                    vols.append({"type": "bind", "source": src, "target": tgt, "read_only": True})
                mflag = f"--mounts {shlex.quote(json.dumps(vols))}"
                for v in vols:
                    print(f"  [mount] {v['source']} -> {v['target']} (read-only)")
            if adapter is not None:
                # What the agent needs from the Harbor installation (for claude-code: the prompt
                # patch of compare/third_party/harbor).
                _ok, _msg = adapter.preflight(HARBOR, env=host_environ)
                if _msg:
                    print(f"  [harbor] {_msg}")
                if not _ok:
                    LEDGER.append(("run", "agent preflight failed"))
                    return report()
            sh(f"{HARBOR} run --path {shlex.quote(a.tasks)} --agent {shlex.quote(a.agent)} "
               f"--model {shlex.quote(model)} --env docker --n-concurrent {a.concurrent} "
               f"--job-name {shlex.quote(jn)} {jobs_flag} {kflag} {host} {ve} {ak} {mflag}"
               + (f" {ae}" if ae else "")
               + "".join(f" --mcp-config {shlex.quote(os.path.abspath(p))}" for p in a.mcp_config), env=host_environ)

        elif name in ("usable", "analyze", "aggregate"):
            job = a.job or newest_job(root)
            if not job:
                print("  no job to look at; skipped")
                continue
            if name == "usable":
                # Harbor reports what a trial scored; this reports whether the trial is a
                # measurement at all: an agent that made no tool call, a sandbox that never
                # worked, a grader that failed and wrote 0.0 like any other 0.0.
                ours("usability.py", job, "usable")
            elif name == "analyze":
                # Harbor's own analysis: `reward_hacking` and `task_specification`.
                sh(f"{HARBOR} analyze {shlex.quote(job)}", allow_fail=True, stage="analyze")
            else:
                ours("aggregate.py", job, "aggregate")

    return report()


if __name__ == "__main__":
    sys.exit(main())
