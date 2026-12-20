#!/usr/bin/env python3
"""Do a benchmark's four statements about the network agree with each other?

A benchmark says what the agent may reach in four places, written at different times by different
means:

  1. `web_mode` in run_policy.json           -- the decision
  2. `network_mode` in the emitted task.toml -- what the container enforces
  3. the web-search switch derived at run time -- what the agent's own (provider-side) tool does
  4. a sentence in the prompt                -- what the AGENT IS TOLD

The fourth is the one that decides behaviour. If a policy is corrected from `none` to `open_web`
and the container is opened, but the prompt still says "There is no network access", the
correction is undone in the one place the agent actually reads, and a run under it looks
completely normal in the trace. The mirror image is an agent whose provider-side search stays on
while the container is closed: it has access it was told it did not have. Both are one statement
contradicting another, and both are invisible to anything that checks a single statement.

    python -m compare.harness.check_web_policy                 # every emitted benchmark
    python -m compare.harness.check_web_policy --benchmark oolong
    python -m compare.harness.check_web_policy --benchmark biomni_eval1 --task-set biomni_eval1_datalake

Exit 2 if any benchmark's statements contradict each other. No model is called.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

try:
    from compare import paths
except ImportError:      # run as a script: put the repository root on the import path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from compare import paths

# What a prompt can assert. Matched against the emitted instruction.md, not the generator source:
# a sentence in a comment is documentation, a sentence in the prompt is the task.
SAYS_CLOSED = re.compile(
    r"\b(no network|no internet|NO network|without network|no web access|offline)\b", re.I)
# Negation-aware. Without the look-behinds, "web search" inside "General web search and page
# fetching are NOT available" would match, and the restricted-allowlist prompt would be reported
# as an invitation to browse.
SAYS_OPEN = re.compile(
    r"(?<!not )(?<!no )\b(?:you (?:have|may) live network|search the web|browse the web|"
    r"may search and fetch|use the open web)\b", re.I)
SAYS_RESTRICTED = re.compile(r"restricted to a fixed list of services", re.I)
SAYS_NO_FILES = re.compile(r"no data (?:files )?(?:are |is )?staged|nothing is staged", re.I)

VALID = ("none", "corpus_retrieval", "open_web")


def task_net(task_dir):
    """[agent] network_mode and allowed_hosts from an emitted task.toml."""
    toml = os.path.join(task_dir, "task.toml")
    if not os.path.isfile(toml):
        return None, None
    section, net, hosts = None, None, None
    for line in open(toml, errors="ignore"):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1]
            continue
        if section != "agent":
            continue
        m = re.match(r'network_mode\s*=\s*"([^"]+)"', s)
        if m:
            net = m.group(1)
        m = re.match(r"allowed_hosts\s*=\s*(\[.*\])", s)
        if m:
            try:
                hosts = json.loads(m.group(1))
            except Exception:
                hosts = None
    return net, hosts


def check(slug, specs, tasks, subdir=None, mode_override=None, hosts_override=None):
    """[(severity, message)] for one benchmark. Empty means every statement agrees.

    `subdir` / `mode_override` / `hosts_override` serve the Claude Code check: the folder of the
    task set under `tasks`, the web mode that agent runs under, and its own list of tool hosts.
    All three None keeps the plain check.
    """
    out = []
    pol_path = os.path.join(specs, slug, "run_policy.json")
    if not os.path.isfile(pol_path):
        return [("FAIL", "no run_policy.json")]
    pol = json.load(open(pol_path))
    mode = mode_override or pol.get("web_mode")
    if hosts_override is not None:   # the coding agent's own list (a policy block direct_agent_arm.tool_hosts)
        pol = dict(pol, tool_hosts=hosts_override)

    if mode not in VALID:
        out.append(("FAIL", f"web_mode={mode!r} is not one of {VALID}"))
    if not pol.get("web_mode_source"):
        out.append(("FAIL", "no web_mode_source -- the decision is unrecorded, so it cannot be "
                            "checked against the benchmark's or the comparator's own rule"))

    inst = sorted(glob.glob(os.path.join(tasks, subdir or slug, f"{slug}-*")))
    if not inst:
        out.append(("skip", "not emitted"))
        return out

    want_net = "public" if mode == "open_web" else "allowlist"
    net, hosts = task_net(inst[0])
    if net != want_net:
        out.append(("FAIL", f"web_mode={mode} wants [agent] network_mode={want_net}, "
                            f"task.toml has {net!r}"))
    if want_net == "allowlist" and hosts:
        out.append(("warn", f"allowed_hosts={hosts} is non-empty; the model endpoint is added at "
                            f"run time, so anything here is an extra grant -- confirm it is meant"))

    ipath = os.path.join(inst[0], "instruction.md")
    if not os.path.isfile(ipath):
        out.append(("FAIL", "no instruction.md"))
        return out
    prompt = open(ipath, errors="ignore").read()
    closed_claim = bool(SAYS_CLOSED.search(prompt))
    open_claim = bool(SAYS_OPEN.search(prompt))

    if mode == "open_web" and closed_claim:
        m = SAYS_CLOSED.search(prompt)
        sent = _sentence(prompt, m.start())
        out.append(("FAIL", f"web_mode=open_web and the container is public, but the PROMPT tells "
                            f"the agent otherwise: \"{sent}\". The policy was opened and the "
                            f"instruction was not, so the agent is told to behave as if closed."))
    # A benchmark may grant a NAMED list of tool hosts. That is a third state, not a shade of
    # open or closed: the container is an allowlist, general search stays off, and the prompt
    # must name what is reachable or the grant is one the agent never uses -- the same failure
    # as an opened container nobody is told about.
    hosts_wanted = pol.get("tool_hosts") or []
    if hosts_wanted:
        if mode == "open_web":
            out.append(("FAIL", "tool_hosts is a restriction and web_mode=open_web is not; one of "
                                "the two is wrong"))
        if not SAYS_RESTRICTED.search(prompt):
            out.append(("FAIL", "tool_hosts is set but the prompt does not tell the agent which "
                                "services it may reach, so the grant cannot be used"))
        missing = [h for h in hosts_wanted if h not in prompt]
        if missing:
            out.append(("FAIL", f"tool_hosts names {missing[:4]} but the prompt does not"))
        return out

    if mode == "open_web" and not closed_claim and not open_claim:
        out.append(("FAIL", "web_mode=open_web and the container is public, but the prompt never "
                            "mentions the network at all, so the agent has no reason to reach for "
                            "it. An opened container the agent is not told about behaves like a "
                            "closed one."))
    if mode != "open_web" and open_claim and not closed_claim:
        m = SAYS_OPEN.search(prompt)
        out.append(("FAIL", f"web_mode={mode} but the prompt invites web use: "
                            f"\"{_sentence(prompt, m.start())}\""))
    if mode != "open_web" and not closed_claim:
        out.append(("warn", "the prompt never says the network is closed. Not wrong, but the agent "
                            "will spend turns discovering it, and those turns are charged"))

    staged = os.path.isdir(os.path.join(inst[0], "environment", "data"))
    if SAYS_NO_FILES.search(prompt) and staged:
        out.append(("FAIL", "the prompt says nothing is staged, but environment/data exists"))
    if mode == "corpus_retrieval" and not staged:
        out.append(("FAIL", "web_mode=corpus_retrieval but no corpus is staged. The label promises "
                            "a corpus the task does not carry, and a closed container then makes "
                            "the task unanswerable rather than retrievable"))
    return out


def _sentence(text, pos):
    a = text.rfind(".", 0, pos) + 1
    b = text.find(".", pos)
    return " ".join(text[a:(b + 1 if b > 0 else len(text))].split())[:180]


def main_claude(a):
    """The four statements for the benchmarks of the Claude Code configuration
    (compare/coding_agents/claude_code/second_configuration.json)."""
    from compare.coding_agents.claude_code import adapter as claude_code_run
    spec = json.load(open(os.path.join(str(paths.REPO), "compare", "coding_agents", "claude_code",
                                       "second_configuration.json")))
    bad = 0
    for slug, b in sorted(spec["benchmarks"].items()):
        if a.benchmark and slug != a.benchmark:
            continue
        pol = json.load(open(os.path.join(a.specs, slug, "run_policy.json")))
        ws, why = claude_code_run.web_setting(slug, pol)
        mode = "open_web" if ws == "live" else pol.get("web_mode")
        res = check(slug, a.specs, a.tasks, subdir=a.task_set_prefix + slug, mode_override=mode,
                    hosts_override=claude_code_run.policy_tool_hosts(pol, False))
        hard = [m for s, m in res if s == "FAIL"]
        if ws != b["web"]:
            hard.append("second_configuration.json says web=%s but the policy gives %s (%s)" % (b["web"], ws, why))
        skip = any(s == "skip" for s, _ in res)
        bad += bool(hard)
        print("  %-5s %-15s web tools %-10s (%s)%s" % ("FAIL" if hard else ("skip" if skip else "ok"), slug,
              "allowed" if ws == "live" else "DISALLOWED", why, "; task set not here" if skip and not hard else ""))
        for m in hard:
            print("          %s" % m)
    return 2 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--specs", default=str(paths.BENCHMARKS),
                    help="folder of benchmark folders (default: benchmarks/ of this repository)")
    ap.add_argument("--tasks", default=str(paths.TASKS),
                    help="folder of emitted task sets (default: $COMPARE_WORK/tasks)")
    ap.add_argument("--benchmark", help="check one instead of all")
    ap.add_argument("--agent", choices=("codex", "claude-code"), default="codex",
                    help="claude-code: check the task sets against the Claude Code tool switch "
                         "(statement 3 = WebSearch/WebFetch allowed or disallowed); default codex")
    ap.add_argument("--task-set-prefix", default="",
                    help="with --agent claude-code: the task set of a benchmark is the folder "
                         "<tasks>/<prefix><slug> (default: no prefix, the same folders as for codex)")
    ap.add_argument("--task-set", default=None,
                    help="with --benchmark: the folder under --tasks that holds the task set (default: the "
                         "benchmark's slug), for a task set a benchmark tool builds from the emission")
    a = ap.parse_args()
    if a.task_set and not a.benchmark:
        ap.error("--task-set needs --benchmark")
    if a.agent == "claude-code":
        return main_claude(a)

    slugs = [a.benchmark] if a.benchmark else sorted(
        d for d in os.listdir(a.specs) if os.path.isdir(os.path.join(a.specs, d)))

    fails = warns = clean = skipped = 0
    for slug in slugs:
        res = check(slug, a.specs, a.tasks, subdir=a.task_set)
        hard = [m for s, m in res if s == "FAIL"]
        soft = [m for s, m in res if s == "warn"]
        if any(s == "skip" for s, _ in res) and not hard:
            skipped += 1
            continue
        if not hard and not soft:
            clean += 1
            continue
        mark = "FAIL" if hard else "warn"
        print(f"  {mark}  {slug}")
        for m in hard:
            print(f"          {m}")
        for m in soft:
            print(f"    note  {m}")
        fails += bool(hard)
        warns += bool(soft) and not hard

    print(f"\n  {clean} consistent, {warns} with notes, {fails} contradictory, "
          f"{skipped} not emitted")
    if fails:
        print("\n  A benchmark whose four statements disagree is running a task nobody wrote.")
        print("  Fix the statement that is wrong, then decide whether trials under it stand.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
