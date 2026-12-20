#!/usr/bin/env python3
"""Command line of the comparison system.

    python -m compare <command> [arguments]

Every command starts a program of this repository that also runs on its own. The arguments after the
command are handed to that program unchanged, and `python -m compare <command> --help` prints the
help of that program. This file only decides which program a command starts.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare import paths  # noqa: E402

PROG = "python -m compare"

# The commands in the order of the paper's method, with the one line `--help` prints for each.
GROUPS = (
    ("Find the benchmarks and the purpose-built (SOTA) agent of each", (
        ("audit", "run the staged audit that builds the benchmark list and finds each SOTA agent"),
    )),
    ("Run a coding agent on a benchmark", (
        ("materialize", "write the instances of a benchmark under $COMPARE_WORK/instances"),
        ("emit", "turn materialized instances into Harbor tasks under $COMPARE_WORK/tasks"),
        ("check", "run a free gate on emitted tasks: web-policy, delivery, oracle or nop"),
        ("run", "run a coding agent on a task set through Harbor, one recorded stage after another"),
        ("score", "the benchmark's own headline metric of a job; `score merge` counts one trial per task over several jobs"),
    )),
    ("Run the purpose-built agent on the same instances", (
        ("sota", "list, show, check, setup, probe, run or score the recipe of a SOTA agent"),
    )),
    ("Compare the two", (
        ("stats", "per-instance records to one row per benchmark: difference, interval, p, verdict"),
        ("report", "the rows as the results table, in Markdown or LaTeX"),
        ("cost", "the cost ratio per benchmark and the cost by outcome"),
    )),
)
COMMANDS = tuple(name for _, rows in GROUPS for name, _ in rows)

# The gates of `check`: (name, program, arguments put before the caller's, one line).
RUN_STAGES = "compare.harness.run_stages"
GATES = (
    ("web-policy", "compare.harness.check_web_policy", (),
     "do the run policy, the task, the web switch and the prompt agree about the network"),
    ("delivery", "compare.harness.check_delivery", (),
     "do the files a task stages reach the container (one Docker image per benchmark)"),
    ("oracle", RUN_STAGES, ("--only", "oracle"),
     "does a correct answer score 1.0 (the `oracle` stage of the `run` command)"),
    ("nop", RUN_STAGES, ("--only", "nop"),
     "does an empty answer score 0.0 (the `nop` stage of the `run` command)"),
)
STATS_MODULE = "compare.stats.cli"
AUDIT_SCRIPT = paths.REPO / "monitor" / "audit" / "run_audit.py"
HELP_FLAGS = ("-h", "--help")


def usage() -> str:
    lines = [f"usage: {PROG} <command> [arguments]", "",
             "Compare a coding agent with a purpose-built (SOTA) agent on the same benchmark instances,",
             "with the same backbone model and the same scorer.", ""]
    width = max(len(name) for name in COMMANDS)
    for title, rows in GROUPS:
        lines.append(f"{title}:")
        lines.extend(f"  {name:{width}s}  {text}" for name, text in rows)
        lines.append("")
    lines.append("The arguments after a command go to its program unchanged;")
    lines.append(f"`{PROG} <command> --help` prints the help of that program.")
    return "\n".join(lines)


def check_usage() -> str:
    width = max(len(name) for name, _, _, _ in GATES)
    lines = [f"usage: {PROG} check <gate> [arguments]", "",
             "The gates that cost nothing and run before a paid run. No model is called.", ""]
    lines.extend(f"  {name:{width}s}  {text}" for name, _, _, text in GATES)
    lines += ["", f"`{PROG} check <gate> --help` prints the help of the program behind a gate.",
              f"`{PROG} run --only manifest,delivery,oracle,nop --tasks <dir>` runs the free stages in one go."]
    return "\n".join(lines)


def score_usage() -> str:
    return "\n".join([
        f"usage: {PROG} score <job directory> [arguments]",
        f"       {PROG} score merge [arguments]",
        "",
        "The first form scores one job (compare/harness/aggregate.py; its help follows). The second counts",
        "one trial per task over a job and the jobs that ran its lost trials again (compare/harness/rerun/merge_scores.py;",
        f"`{PROG} score merge --help`).",
        ""])


def start(module: str, prog: str, argv: list[str]):
    """Call `main()` of a program of this repository as if it had been started with `argv`."""
    saved = sys.argv
    sys.argv = [prog, *argv]
    try:
        return importlib.import_module(module).main()
    finally:
        sys.argv = saved


def cmd_audit(argv: list[str]):
    if not AUDIT_SCRIPT.is_file():
        print(f"the audit driver is expected at {AUDIT_SCRIPT}; it is not there", file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, str(AUDIT_SCRIPT), *argv])


def cmd_check(argv: list[str]):
    if not argv or argv[0] in HELP_FLAGS:
        print(check_usage())
        return 0 if argv else 2
    for name, module, before, _ in GATES:
        if name == argv[0]:
            return start(module, f"{PROG} check {name}", [*before, *argv[1:]])
    print(f"error: unknown gate {argv[0]!r}; the gates are {', '.join(g[0] for g in GATES)}", file=sys.stderr)
    return 2


def cmd_score(argv: list[str]):
    if argv and argv[0] == "merge":
        return start("compare.harness.rerun.merge_scores", f"{PROG} score merge", argv[1:])
    if any(arg in HELP_FLAGS for arg in argv):
        print(score_usage())
    return start("compare.harness.aggregate", f"{PROG} score", argv)


def cmd_sota(argv: list[str]):
    from compare.sota.__main__ import main as sota_main
    return sota_main(argv)


def cmd_stats(command: str, argv: list[str]):
    try:
        stats_cli = importlib.import_module(STATS_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != STATS_MODULE:
            raise
        print(f"the `{command}` command is expected in {paths.REPO / 'compare' / 'stats' / 'cli.py'}; "
              f"it is not there", file=sys.stderr)
        return 2
    import argparse
    parser = argparse.ArgumentParser(prog=PROG, add_help=False)
    stats_cli.add_commands(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args([command, *argv])
    return args.func(args)


def main(argv: list[str] | None = None):
    """Entry point; `argv` is the argument list after `python -m compare` (default: sys.argv[1:])."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in HELP_FLAGS:
        print(usage())
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command == "audit":
        return cmd_audit(rest)
    if command == "materialize":
        return start("compare.harness.materialize", f"{PROG} materialize", rest)
    if command == "emit":
        return start("compare.harness.emit_tasks", f"{PROG} emit", rest)
    if command == "check":
        return cmd_check(rest)
    if command == "run":
        return start(RUN_STAGES, f"{PROG} run", rest)
    if command == "score":
        return cmd_score(rest)
    if command == "sota":
        return cmd_sota(rest)
    if command in ("stats", "report", "cost"):
        return cmd_stats(command, rest)
    print(f"error: unknown command {command!r}; the commands are {', '.join(COMMANDS)}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
