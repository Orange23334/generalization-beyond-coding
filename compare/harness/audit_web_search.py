#!/usr/bin/env python3
"""Did the agent search the web on a benchmark that forbids it, and did it matter?

WHY THIS IS NEEDED. Codex's `web_search` tool is executed by the MODEL PROVIDER, on the provider's
servers. The egress sidecar never sees it, so a task built with `web_mode: none` and a correctly
closed container can still have an agent searching the open web: one /responses call carrying
tools:[{"type":"web_search"}] opens a page and returns its content with a url_citation. Claude
Code's WebSearch runs on the provider's servers in the same way.

`run_stages.py` sets the switch from each benchmark's `web_mode` and fails closed. This script
audits jobs after the fact, in particular jobs that were started in another way.

    python -m compare.harness.audit_web_search --jobs $COMPARE_WORK/jobs
    python -m compare.harness.audit_web_search --jobs /path/to/jobs --show-queries [--agent claude-code]

THE ONE QUESTION THAT DECIDES IT is whether searching was ALLOWED. `web_mode: open_web`
benchmarks are supposed to search (GISA is an open-web information-seeking benchmark), which is
not a violation.

EVERY TRIAL THAT SEARCHED AGAINST ITS OWN web_mode IS RE-RUN, whatever it scored. Score is not
the test, though it is tempting: an agent can search for the literal gold value and still get the
problem wrong, which reads like proof that the search did no harm. It is not proof. The trace
records what was searched for and never what came back, so "it did not help" is an inference the
evidence cannot support. A search also consumes turns and steers the reasoning after it, so a
trial that searched and failed is not the trial that never had the option. The trial had access
its benchmark forbids; it was therefore not measuring that benchmark, and that holds for a wrong
answer exactly as much as a right one.

Re-running is per TRIAL, not per benchmark. The trials that did not search are unaffected.
"""
import argparse
import collections
import glob
import json
import os
import sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from compare import paths  # noqa: E402


def _policy(slug, root):
    for p in (os.path.join(root, slug, "run_policy.json"),):
        if os.path.exists(p):
            try:
                return json.load(open(p))
            except Exception:
                return None
    return None


def _searches(path):
    """(n_completed, [queries]) from one codex.txt."""
    n, qs = 0, []
    for line in open(path, errors="ignore"):
        if "web_search" not in line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        it = d.get("item", {})
        if it.get("type") not in ("web_search", "web_search_call"):
            continue
        if d.get("type") == "item.completed":
            n += 1
        act = it.get("action") or {}
        q = it.get("query") or act.get("query") or act.get("url")
        if q:
            qs.append(str(q))
    return n, qs


def _job_agent(job_dir):
    """The agent a job ran, from its config, else from the `<agent>__<benchmark>` eval key."""
    try:
        return json.load(open(os.path.join(job_dir, "config.json")))["agents"][0]["name"]
    except Exception:
        pass
    try:
        evals = json.load(open(os.path.join(job_dir, "result.json")))["stats"]["evals"]
        return next(iter(evals)).split("__")[0]
    except Exception:
        return None


def _rewards(job_dir):
    """{trial_dir_name: reward} for a finished job."""
    out = {}
    try:
        d = json.load(open(os.path.join(job_dir, "result.json")))
    except Exception:
        return out
    for ev in d.get("stats", {}).get("evals", {}).values():
        for val, names in ev.get("reward_stats", {}).get("reward", {}).items():
            for n in names:
                out[n] = float(val)
        # A trial absent from reward_stats did not score. Recording that explicitly matters:
        # "no entry" and "scored 0" read the same in a summary and mean different things when
        # deciding what to re-run.
    return out


def main_claude(a):
    """The same audit for Claude Code trials.

    A web call is a WebSearch or WebFetch tool_use (or an MCP search tool, trace.WEB_TOOLS) with a
    non-error tool_result, in the main transcript or any subagent's. WebSearch runs on Anthropic's
    servers, WebFetch and an MCP tool from the container; on a closed benchmark WebSearch and WebFetch
    are disallowed (`--disallowedTools`) and no MCP tool is configured, so any call there is against
    policy. Whether a benchmark is open comes from the same function run_stages.py uses for
    claude-code (the adapter's web_setting).
    """
    from compare.coding_agents.claude_code.trace import ClaudeTrial
    from compare.coding_agents.claude_code import adapter as cc_adapter
    traces = glob.glob(os.path.join(a.jobs, "**", "agent", "claude-code.txt"), recursive=True)
    if not traces:
        print(f"  no claude-code traces under {a.jobs}", file=sys.stderr)
        return 2
    blind = []
    for job in sorted(glob.glob(os.path.join(a.jobs, "*") + os.sep)):
        if _job_agent(job) != "claude-code":
            continue
        for d in sorted(glob.glob(os.path.join(job, "*") + os.sep)):
            if os.path.isdir(os.path.join(d, "agent")) and not os.path.exists(os.path.join(d, "agent", "claude-code.txt")):
                blind.append(os.path.basename(d.rstrip(os.sep)))
    if blind:
        print(f"  NOT COVERED: {len(blind)} claude-code trial(s) left no stream-json trace: {blind[:8]}")
        print()
    seen, searched = collections.Counter(), collections.Counter()
    violations, allowed, reward_cache = [], [], {}
    for t in sorted(traces):
        tdir = os.path.dirname(os.path.dirname(t))
        trial = os.path.basename(tdir)
        job = os.path.dirname(tdir)
        slug = trial.split("-0")[0]
        seen[slug] += 1
        ct = ClaudeTrial(tdir)
        done = [c for c in ct.web_calls if c.completed]
        n_any = len(ct.web_calls)
        if not n_any:
            continue
        searched[slug] += 1
        if job not in reward_cache:
            reward_cache[job] = _rewards(job)
        rew = reward_cache[job].get(trial)
        pol = _policy(slug, a.specs)
        ws, _ = cc_adapter.web_setting(slug, pol)
        qs = ["%s%s: %s" % (c["name"], " (subagent)" if c.get("side") else "",
                            c["input"].get("query") or c["input"].get("url") or "") for c in ct.web_calls]
        rec = (slug, trial, os.path.basename(job), ws, len(done), n_any, rew, qs)
        (allowed if ws == "live" else violations).append(rec)
    print(f"  {len(traces)} claude-code trace(s) across {len(seen)} benchmark(s); "
          f"{sum(searched.values())} made a web tool call")
    print()
    if allowed:
        print(f"  ALLOWED -- open row, web tools are part of the task ({len(allowed)}):")
        for slug, trial, job, ws, n, n_any, rew, qs in allowed:
            print(f"    {slug:<16} {trial[:30]:<30} {n:>3} completed / {n_any} web call(s)  reward={rew}")
            if a.show_queries:
                for q in qs[:4]:
                    print(f"        {q[:110]}")
        print()
    if not violations:
        print("  No trial made a web call on a closed row.")
        return 0
    print(f"  AGAINST POLICY ({len(violations)}) -- closed row, WebSearch/WebFetch should have been disallowed.")
    print("  Every one is re-run, whatever it scored (see the Codex explanation in this file's docstring):")
    for slug, trial, job, ws, n, n_any, rew, qs in violations:
        print(f"    {slug:<16} {trial[:30]:<30} {n_any:>3} web call(s)  reward={rew}")
        for q in qs[:4] if a.show_queries else []:
            print(f"        {q[:110]}")
    return 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", default=str(paths.JOBS))
    ap.add_argument("--specs", default=str(paths.BENCHMARKS),
                    help="folder of benchmark folders, each with its run_policy.json")
    ap.add_argument("--show-queries", action="store_true",
                    help="Print what was searched for. Read these -- a query containing the gold "
                         "value is a different problem from a query about background knowledge.")
    ap.add_argument("--agent", choices=("codex", "claude-code"), default="codex",
                    help="whose traces to audit (default codex); claude-code counts completed "
                         "WebSearch/WebFetch tool calls, main chain and subagents")
    a = ap.parse_args()
    if a.agent == "claude-code":
        return main_claude(a)

    reward_cache_pre = {}
    traces = glob.glob(os.path.join(a.jobs, "**", "agent", "codex.txt"), recursive=True)
    if not traces:
        print(f"  no codex traces under {a.jobs}", file=sys.stderr)
        return 2

    # WHAT THIS AUDIT CANNOT SEE, reported before what it can. An audit that lists only its
    # findings invites the reading that everything else was checked and was clean. A CODEX trial
    # with no trace was not checked at all -- and "no trace" is not "no search", it is "no usable
    # run". oracle and nop trials are skipped: they never invoke codex, so they cannot search.
    blind = []
    for job in sorted(glob.glob(os.path.join(a.jobs, "*") + os.sep)):
        if _job_agent(job) != "codex":
            continue
        for d in sorted(glob.glob(os.path.join(job, "*") + os.sep)):
            if not os.path.isdir(os.path.join(d, "agent")):
                continue
            if os.path.exists(os.path.join(d, "agent", "codex.txt")):
                continue
            trial = os.path.basename(d.rstrip(os.sep))
            if job not in reward_cache_pre:
                reward_cache_pre[job] = _rewards(job.rstrip(os.sep))
            blind.append((trial, os.path.basename(job.rstrip(os.sep)),
                          reward_cache_pre[job].get(trial)))
    if blind:
        graded = [b for b in blind if b[2] is not None]
        print(f"  NOT COVERED: {len(blind)} codex trial(s) left no trace, so this audit says")
        print("  nothing about them. Expect these to be trials that errored out.")
        if graded:
            print(f"    {len(graded)} of them HAVE a reward -- a trial scored without leaving a")
            print("    trace. Fix the audit's coverage before trusting anything below:")
            for t, j, r in graded[:8]:
                print(f"      {t[:34]:<34} {j[:24]:<24} reward={r}")
        else:
            print("    None of them scored, so no reported number depends on an unseen trial.")
        print()

    seen = collections.Counter()
    searched = collections.Counter()
    violations = []
    allowed = []
    reward_cache = {}

    for t in sorted(traces):
        trial = os.path.basename(os.path.dirname(os.path.dirname(t)))
        job = os.path.dirname(os.path.dirname(os.path.dirname(t)))
        slug = trial.split("-0")[0]
        seen[slug] += 1
        n, qs = _searches(t)
        if not n:
            continue
        searched[slug] += 1
        if job not in reward_cache:
            reward_cache[job] = _rewards(job)
        rew = reward_cache[job].get(trial)
        pol = _policy(slug, a.specs)
        mode = (pol or {}).get("web_mode")
        rec = (slug, trial, os.path.basename(job), mode, n, rew, qs)
        (allowed if mode == "open_web" else violations).append(rec)

    print(f"  {len(traces)} codex trace(s) across {len(seen)} benchmark(s); "
          f"{sum(searched.values())} used web search")
    print()

    if allowed:
        print(f"  ALLOWED -- web_mode is open_web, searching is the task ({len(allowed)}):")
        for slug, trial, job, mode, n, rew, _ in allowed:
            print(f"    {slug:<16} {trial[:30]:<30} {n:>3} searches  reward={rew}")
        print()

    if not violations:
        print("  No trial searched on a benchmark that forbids it.")
        return 0

    print(f"  AGAINST POLICY ({len(violations)}) -- web_mode is not open_web. EVERY ONE OF THESE")
    print("  MUST BE RE-RUN, whatever it scored:")
    for slug, trial, job, mode, n, rew, qs in violations:
        print(f"    {slug:<16} {trial[:30]:<30} web_mode={str(mode):<10} "
              f"{n:>3} searches  reward={rew}")
        if a.show_queries:
            for q in qs[:4]:
                print(f"        {q[:110]}")
    print()
    print("  WHY SCORE IS NOT THE TEST. It is tempting to keep the ones that scored 0.0 on the")
    print("  grounds that searching did not help. That is an INFERENCE, not an observation: the")
    print("  trace records what was searched for and never what came back, so 'it did not help'")
    print("  cannot be read off it. A search also consumes turns and steers the reasoning that")
    print("  follows, so a trial that searched and then failed is not the same trial as one that")
    print("  never had the option. It had access the benchmark forbids, which means it was not")
    print("  measuring that benchmark -- and that is true of a wrong answer as much as a right")
    print("  one. Re-run them under the current run_stages, which sets -c web_search from")
    print("  web_mode and fails closed.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
