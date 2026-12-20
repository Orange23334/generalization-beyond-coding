#!/usr/bin/env python3
"""Check that patch 0001 leaves the argv path of the Codex command unchanged. Free: no Docker, no model.

An instruction under the threshold must produce the same command before and after the patch.
Only then are results measured on an unpatched Harbor comparable with results measured on a
patched one. This is checked mechanically rather than by reading the diff.

The check is not a diff. It pulls the `command=(...)` expression out of BOTH revisions' ASTs and
evaluates each under the same bindings, so it compares the string the container would actually
receive. A conditional that renders identically is what matters; how it is written is not.

    python verify_stdin_patch.py --harbor /path/to/harbor --base 66af050

`--harbor` is a git checkout of Harbor with the patch applied. Exit 0 means every short-path case
is byte-identical.
"""
import argparse
import ast
import shlex
import subprocess
import sys
from pathlib import Path

REL = "src/harbor/agents/installed/codex.py"


def command_expr(source):
    """The `command=` keyword of the exec_as_agent call that launches codex."""
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "exec_as_agent"):
            for kw in node.keywords:
                if kw.arg == "command":
                    src = ast.unparse(kw.value)
                    if "codex exec" in src:
                        return src
    raise SystemExit("could not find the codex exec command expression")


class _Paths:
    agent_dir = Path("/agent")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--harbor", required=True)
    ap.add_argument("--base", default="66af050", help="Commit the patch applies on top of.")
    a = ap.parse_args()

    before = subprocess.check_output(
        ["git", "-C", a.harbor, "show", f"{a.base}:{REL}"], text=True)
    after = Path(a.harbor, REL).read_text()

    old, new = command_expr(before), command_expr(after)
    common = dict(
        EnvironmentPaths=_Paths,
        model="gpt-5.6-sol",
        cli_flags_arg="--flag x ",
        self=type("S", (), {"_OUTPUT_FILENAME": "out.log"})(),
        remote_prompt_path="/tmp/codex_prompt.txt",
    )

    # Cases chosen for what each could break: resume rewrites the subcommand; quotes exercise
    # shlex.quote's rewriting; 80 KB is a long instruction that still travels on the argv path.
    cases = [
        ("plain", "solve this problem"),
        ("apostrophes", "it's a test with 'quotes' and \"doubles\" in it"),
        ("newlines", "line one\nline two\n\nline four"),
        ("80KB", "x" * 80_000),
    ]
    bad = 0
    for resume in (False, True):
        for label, text in cases:
            ns = dict(common, resume_run=resume,
                      escaped_instruction=shlex.quote(text), use_stdin=False)
            got_old = eval(old, {}, dict(ns))
            got_new = eval(new, {}, dict(ns))
            ok = got_old == got_new
            bad += not ok
            print(f"  resume={str(resume):5s} {label:12s} {'identical' if ok else 'DIFFERS'}")
            if not ok:
                print(f"    before: {got_old}")
                print(f"    after:  {got_new}")

    ns = dict(common, resume_run=False, escaped_instruction="'ignored'", use_stdin=True)
    print(f"\n  the long path renders as:\n    {eval(new, {}, dict(ns))}")

    if bad:
        print(f"\n  {bad} case(s) differ on the argv path. Results from an unpatched Harbor are "
              f"not comparable with results from this one.")
        return 1
    print("\n  the argv path is byte-identical. Results measured on an unpatched Harbor stand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
