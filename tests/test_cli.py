#!/usr/bin/env python3
"""The single command line: `python -m compare <command>`. Offline; nothing is started but help texts.

    PYTHONPATH=<repository> python3 -m unittest tests/test_cli.py      (or pytest)

Every command answers `--help` with exit status 0, the top-level help lists the commands in the
order of the method, and an unknown command or gate is refused with a non-zero exit status.
"""
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from compare import cli  # noqa: E402

ORDER = ("audit", "materialize", "emit", "check", "run", "score", "sota", "stats", "report", "cost")
SOTA_COMMANDS = ("list", "show", "check", "setup", "probe", "run", "score")


def run(*args):
    """`python -m compare <args>` from an empty folder, with the repository on the import path."""
    env = dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(prefix="cli_test_") as cwd:
        env["COMPARE_WORK"] = os.path.join(cwd, "work")
        env["AUDIT_ROOT"] = os.path.join(cwd, "audit")
        return subprocess.run([sys.executable, "-m", "compare", *args], cwd=cwd, env=env,
                              capture_output=True, text=True, timeout=120)


class TopLevel(unittest.TestCase):
    def test_commands_are_listed_in_the_order_of_the_method(self):
        self.assertEqual(cli.COMMANDS, ORDER)
        p = run("--help")
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = p.stdout.splitlines()
        rows = [line.split()[0] for line in lines if line.startswith("  ") and line.split()]
        self.assertEqual(tuple(rows), ORDER)
        for line in lines:
            if line.startswith("  "):
                self.assertGreater(len(line.split(None, 1)), 1, "a command without its line: %r" % line)

    def test_no_command_prints_the_help_and_fails(self):
        p = run()
        self.assertEqual(p.returncode, 2)
        self.assertIn("usage: python -m compare", p.stdout)

    def test_started_by_path_without_an_import_path(self):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory(prefix="cli_test_") as cwd:
            for target in (os.path.join(REPO, "compare", "cli.py"), os.path.join(REPO, "compare")):
                p = subprocess.run([sys.executable, target, "--help"], cwd=cwd, env=env,
                                   capture_output=True, text=True, timeout=120)
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                self.assertIn("usage: python -m compare", p.stdout)

    def test_unknown_command_is_refused(self):
        p = run("no-such-command")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown command", p.stderr)

    def test_unknown_gate_is_refused(self):
        p = run("check", "no-such-gate")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown gate", p.stderr)
        self.assertEqual(run("check").returncode, 2)


class Help(unittest.TestCase):
    def check_help(self, *args, expect=None):
        p = run(*args, "--help")
        self.assertEqual(p.returncode, 0, "%s --help: %s" % (" ".join(args), p.stderr[-2000:]))
        self.assertTrue(p.stdout.strip(), "%s --help printed nothing" % " ".join(args))
        if expect:
            self.assertIn(expect, p.stdout)
        return p.stdout

    def test_every_command_answers_help(self):
        for command in ORDER:
            with self.subTest(command=command):
                self.check_help(command)

    def test_help_is_the_help_of_the_program_behind_the_command(self):
        self.check_help("materialize", expect="--ids")
        self.check_help("emit", expect="--web-mode")
        self.check_help("run", expect="--reasoning-effort")
        self.check_help("score", expect="--prefer-spec")
        self.check_help("score", "merge", expect="--jobs")
        self.check_help("stats", expect="--unified")
        self.check_help("report", expect="--format")
        self.check_help("cost", expect="--records")
        self.check_help("audit", expect="--tier")

    def test_every_gate_answers_help(self):
        self.assertEqual([gate[0] for gate in cli.GATES], ["web-policy", "delivery", "oracle", "nop"])
        text = self.check_help("check")
        for name, _, _, _ in cli.GATES:
            with self.subTest(gate=name):
                self.assertIn(name, text)
                self.check_help("check", name, expect="usage: python -m compare check " + name)

    def test_every_sota_command_answers_help(self):
        text = self.check_help("sota")
        for name in SOTA_COMMANDS:
            with self.subTest(command=name):
                self.assertIn(name, text)
                self.check_help("sota", name, expect="usage: python -m compare sota " + name)


class PassThrough(unittest.TestCase):
    def test_arguments_reach_the_program_unchanged(self):
        seen = []

        class Program:
            @staticmethod
            def main():
                seen.append(list(sys.argv))
                return 7

        original = cli.importlib.import_module
        cli.importlib.import_module = lambda name: Program
        try:
            self.assertEqual(cli.main(["run", "--tasks", "a b", "--only", "oracle,nop", "--", "-x"]), 7)
            self.assertEqual(cli.main(["check", "nop", "--tasks", "t"]), 7)
            self.assertEqual(cli.main(["score", "merge", "--jobs", "j1", "j2"]), 7)
        finally:
            cli.importlib.import_module = original
        self.assertEqual(seen[0], ["python -m compare run", "--tasks", "a b", "--only", "oracle,nop", "--", "-x"])
        self.assertEqual(seen[1], ["python -m compare check nop", "--only", "nop", "--tasks", "t"])
        self.assertEqual(seen[2], ["python -m compare score merge", "--jobs", "j1", "j2"])

    def test_the_argument_list_of_the_caller_is_restored(self):
        before = list(sys.argv)
        with self.assertRaises(SystemExit) as raised:
            cli.main(["materialize", "--no-such-option"])
        self.assertNotEqual(raised.exception.code, 0)
        self.assertEqual(sys.argv, before)


if __name__ == "__main__":
    unittest.main()
