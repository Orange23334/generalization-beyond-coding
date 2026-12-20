#!/usr/bin/env python3
"""run_stages.py renders the documented `harbor run` command for both coding agents.

Free and offline: a stub `harbor` records its argv and environment instead of running anything; the
delivery check, the preflight, usability and aggregate are stubs too, and the run policies are written
by the test. Nothing reaches Docker, a network or a model.

    PYTHONPATH=<repository> python3 -m unittest tests.harness.test_run_stages      (or pytest)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAKE_OPENAI_KEY = "sk-" + "t" * 20                 # built at run time: no key-shaped literal in the file
FAKE_ANTHROPIC_KEY = "sk-ant-" + "t" * 20

STUB_HARBOR = r'''#!{python}
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
keep = {{k: os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY",
        "OPENAI_BASE_URL", "PYTHON_DOTENV_DISABLED", "DOCKER_BUILDKIT")}}
with open(os.path.join(here, "stub.log"), "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "env": keep,
                        "agent_relevant": sorted(k for k in os.environ if k.startswith(("CLAUDE_", "ANTHROPIC_", "OPENAI_", "MAX_THINKING")))}}) + "\n")
if len(sys.argv) > 1 and sys.argv[1] == "run":
    agent = sys.argv[sys.argv.index("--agent") + 1] if "--agent" in sys.argv else ""
    jobs = sys.argv[sys.argv.index("--jobs-dir") + 1]
    os.makedirs(jobs, exist_ok=True)
    d = os.path.join(jobs, "stubjob_%03d" % len(os.listdir(jobs)))
    os.makedirs(d)
    json.dump({{"stats": {{"evals": {{"x": {{"n_errors": 0, "metrics": [{{"mean": 1.0 if agent == "oracle" else 0.0}}]}}}}}}}},
              open(os.path.join(d, "result.json"), "w"))
sys.exit(0)
'''
TASK_TOML = {
    "closed": ('[task]\nname = "{name}"\n\n[agent]\ntimeout_sec = 900.0\nnetwork_mode = "allowlist"\n'
               'allowed_hosts = []\n\n[verifier]\ntimeout_sec = 300.0\n\n[environment]\nnetwork_mode = "public"\n'),
    "open": ('[task]\nname = "{name}"\n\n[agent]\ntimeout_sec = 900.0\nnetwork_mode = "public"\n\n'
             '[verifier]\ntimeout_sec = 300.0\nnetwork_mode = "public"\n\n[environment]\nnetwork_mode = "public"\n'),
}
POLICIES = {
    "closedbench": {"web_mode": "none", "k": 3},
    "openbench": {"web_mode": "open_web"},
    # closed for a purpose-built agent's tools, with a block that gives the coding agent the official open setting
    "toolbench": {"web_mode": "none", "tool_hosts": ["records.example.org"],
                  "direct_agent_arm": {"web_mode": "open_web", "tool_hosts": []}},
    "nopolicy": None,
}


def make_tree(root):
    """A copy of the code under test with stubbed neighbours, synthetic benchmarks and task sets."""
    os.makedirs(os.path.join(root, "compare", "harness"))
    shutil.copy(os.path.join(REPO, "compare", "paths.py"), os.path.join(root, "compare"))
    ign = shutil.ignore_patterns("__pycache__", "ids", "tools")
    shutil.copytree(os.path.join(REPO, "compare", "coding_agents"), os.path.join(root, "compare", "coding_agents"), ignore=ign)
    shutil.copytree(os.path.join(REPO, "compare", "harness", "rerun"), os.path.join(root, "compare", "harness", "rerun"),
                    ignore=ign)
    h = os.path.join(root, "compare", "harness")
    shutil.copy(os.path.join(REPO, "compare", "harness", "run_stages.py"), h)
    open(os.path.join(h, "preflight_allowlist.sh"), "w").write("#!/bin/bash\necho PREFLIGHT \"$@\"\nexit 0\n")
    for s in ("check_delivery.py", "usability.py", "aggregate.py"):
        open(os.path.join(h, s), "w").write("import sys\nprint('STUB %s', sys.argv[1:])\n" % s)
    for slug, pol in POLICIES.items():
        if pol is not None:
            os.makedirs(os.path.join(root, "benchmarks", slug))
            json.dump(pol, open(os.path.join(root, "benchmarks", slug, "run_policy.json"), "w"))
        for i in range(2):
            t = os.path.join(root, "work", "tasks", slug, "%s-%05d" % (slug, i))
            os.makedirs(os.path.join(t, "tests"))
            kind = "open" if slug == "openbench" else "closed"
            open(os.path.join(t, "task.toml"), "w").write(TASK_TOML[kind].format(name=os.path.basename(t)))
            json.dump({"benchmark": slug}, open(os.path.join(t, "tests", "meta.json"), "w"))
    os.makedirs(os.path.join(root, "mnt"))
    hb = os.path.join(root, "harbor")
    open(hb, "w").write(STUB_HARBOR.format(python=sys.executable))
    os.chmod(hb, 0o755)
    # a stand-in for the Harbor package that carries the claude-code prompt patch (its marker string)
    fake = os.path.join(root, "fakeharbor", "harbor", "agents", "installed")
    os.makedirs(fake)
    for d in ("harbor", "harbor/agents", "harbor/agents/installed"):
        open(os.path.join(root, "fakeharbor", d, "__init__.py"), "w").close()
    open(os.path.join(fake, "claude_code.py"), "w").write('PROMPT_FILE = "/tmp/claude_prompt.txt"\n')
    # ... and one without it
    bare = os.path.join(root, "fakeharbor_unpatched", "harbor", "agents", "installed")
    os.makedirs(bare)
    for d in ("harbor", "harbor/agents", "harbor/agents/installed"):
        open(os.path.join(root, "fakeharbor_unpatched", d, "__init__.py"), "w").close()
    open(os.path.join(bare, "claude_code.py"), "w").write("PROMPT_FILE = None\n")
    return root


class RunStages(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="run_stages_test_")
        self.root = make_tree(os.path.join(self._td.name, "T"))

    def tearDown(self):
        self._td.cleanup()

    def run_stages(self, args, env_extra, patched=True):
        env = {"PATH": os.environ["PATH"], "HOME": self._td.name, "HARBOR": os.path.join(self.root, "harbor"),
               "COMPARE_WORK": os.path.join(self.root, "work"), "PYTHONDONTWRITEBYTECODE": "1"}
        env["PYTHONPATH"] = os.path.join(self.root, "fakeharbor" if patched else "fakeharbor_unpatched")
        env.update(env_extra)
        log = os.path.join(self.root, "stub.log")
        if os.path.exists(log):
            os.remove(log)
        p = subprocess.run([sys.executable, os.path.join(self.root, "compare", "harness", "run_stages.py")] + args,
                           cwd=self.root, env=env, capture_output=True, text=True, timeout=300)
        calls = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
        return p.returncode, p.stdout + p.stderr, calls

    def tasks(self, slug):
        return os.path.join("work", "tasks", slug)

    # ---- Codex -----------------------------------------------------------------------------------------------
    OAI = {"OPENAI_API_KEY": FAKE_OPENAI_KEY, "OPENAI_BASE_URL": "https://endpoint.example.com/v1"}

    def test_codex_closed_benchmark(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench"), "--agent", "codex", "--only", "run"], self.OAI)
        self.assertEqual(rc, 0, out)
        argv = calls[-1]["argv"]
        s = " ".join(argv)
        self.assertEqual(argv[:3], ["run", "--path", self.tasks("closedbench")])
        self.assertIn("--agent codex --model openai/gpt-5.6-sol --env docker --n-concurrent 4", s)
        self.assertIn("--ak reasoning_effort=medium", s)
        self.assertIn("--ak web_search=disabled", s)
        self.assertIn("--ak version=0.149.1", s)
        self.assertIn("--allow-agent-host endpoint.example.com", s)
        self.assertIn("--jobs-dir " + os.path.join(self.root, "work", "jobs"), s)
        self.assertNotIn("--ae", argv)
        self.assertNotIn(" -k ", s)                                   # one attempt
        self.assertIsNone(calls[-1]["env"]["DOCKER_BUILDKIT"])        # set only with --docker-buildkit
        self.assertNotIn(FAKE_OPENAI_KEY, out)

    def test_codex_open_benchmark_and_caller_values_win(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("openbench"), "--agent", "codex", "--only", "run",
                                          "--model", "my-route-model", "--ak", "version=0.150.0", "--ak", "config=/x/p.toml",
                                          "--reasoning-effort", "high", "--docker-buildkit", "1", "--concurrent", "2"], self.OAI)
        s = " ".join(calls[-1]["argv"])
        self.assertIn("--ak web_search=live", s)
        self.assertIn("--ak version=0.150.0", s)
        self.assertNotIn("0.149.1", s)
        self.assertIn("--ak reasoning_effort=high", s)
        self.assertIn("--model my-route-model", s)
        self.assertEqual(calls[-1]["env"]["DOCKER_BUILDKIT"], "1")

    def test_codex_web_fails_closed(self):
        for slug in ("nopolicy",):
            rc, out, calls = self.run_stages(["--tasks", self.tasks(slug), "--agent", "codex", "--only", "run"], self.OAI)
            self.assertIn("web_search=disabled", " ".join(calls[-1]["argv"]), out)
            self.assertIn("disabling search rather than assuming it is allowed", out)

    def test_codex_policy_tool_hosts_and_mount(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("toolbench"), "--agent", "codex", "--only", "run",
                                          "--extra-allow-host", "172.17.0.1", "--mount-ro", "mnt:/data/corpus"], self.OAI)
        s = " ".join(calls[-1]["argv"])
        self.assertIn("--allow-agent-host endpoint.example.com --allow-agent-host records.example.org "
                      "--allow-agent-host 172.17.0.1", s)
        self.assertIn("web_search=disabled", s)                       # Codex reads the top-level web_mode
        self.assertIn('"read_only": true', s)
        rc, out, calls = self.run_stages(["--tasks", self.tasks("toolbench"), "--agent", "codex", "--only", "run",
                                          "--no-policy-tool-hosts"], self.OAI)
        self.assertNotIn("records.example.org", " ".join(calls[-1]["argv"]))

    def test_codex_attempts_policy_and_missing_key(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench"), "--agent", "codex", "--only", "run",
                                          "--attempts", "policy"], self.OAI)
        self.assertIn(" -k 3 ", " ".join(calls[-1]["argv"]) + " ")
        rc, out, calls = self.run_stages(["--tasks", self.tasks("nopolicy"), "--agent", "codex", "--only", "run",
                                          "--attempts", "policy"], self.OAI)
        self.assertEqual((rc, calls), (2, []), out)                  # refuses to fall back to k=1 in silence
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench"), "--agent", "codex", "--only", "run"], {})
        self.assertEqual(calls, [])
        self.assertIn("OPENAI_API_KEY is not set", out)

    def test_free_gates_and_after_run_stages(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench"), "--only", "delivery,oracle,nop,preflight"], self.OAI)
        self.assertEqual(rc, 0, out)
        self.assertEqual([c["argv"][c["argv"].index("--agent") + 1] for c in calls], ["oracle", "nop"])
        self.assertIn("PREFLIGHT endpoint.example.com", out)
        self.assertIn("STUB check_delivery.py", out)
        rc, out, calls = self.run_stages(["--job", os.path.join("work", "jobs", "j1"), "--only", "usable,aggregate"], {})
        self.assertIn("STUB usability.py", out)
        self.assertIn("STUB aggregate.py", out)

    def test_agent_without_adapter_is_refused_for_paid_stages(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench"), "--agent", "some-other-agent",
                                          "--only", "run"], self.OAI)
        self.assertEqual((rc, calls), (2, []), out)
        self.assertIn("no adapter", out)

    # ---- Claude Code -----------------------------------------------------------------------------------------
    CC = ["--agent", "claude-code", "--only", "run"]
    CCENV = {"ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY, "OPENAI_API_KEY": FAKE_OPENAI_KEY,
             "OPENAI_BASE_URL": "https://judge.example.com/v1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "999",
             "MAX_THINKING_TOKENS": "5", "CLAUDE_CODE_EFFORT_LEVEL": "max", "ANTHROPIC_BASE_URL": "https://wrong.example.com"}

    def test_claude_closed_benchmark(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench")] + self.CC, self.CCENV)
        self.assertEqual(rc, 0, out)
        s = " ".join(calls[-1]["argv"])
        self.assertIn("--agent claude-code --model anthropic/claude-opus-5-5", s)
        self.assertIn("--ak disallowed_tools=WebSearch,WebFetch", s)
        self.assertNotIn("web_search=", s)
        self.assertIn("--allow-agent-host api.anthropic.com", s)
        self.assertNotIn("judge.example.com", s)
        self.assertNotIn("wrong.example.com", s)
        self.assertIn("--ak version=2.1.319", s)
        self.assertIn("--ak reasoning_effort=medium", s)
        for ae in ("CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1", "CLAUDE_CODE_EFFORT_LEVEL=medium",
                   "ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-haiku-5-5", "ANTHROPIC_DEFAULT_OPUS_MODEL=claude-opus-5-5",
                   "ANTHROPIC_DEFAULT_SONNET_MODEL=claude-opus-5-5"):
            self.assertIn("--ae " + ae, s)
        env = calls[-1]["env"]
        self.assertEqual(env["ANTHROPIC_API_KEY"], FAKE_ANTHROPIC_KEY)
        self.assertIsNone(env["ANTHROPIC_BASE_URL"])
        self.assertEqual(env["PYTHON_DOTENV_DISABLED"], "1")
        self.assertEqual(calls[-1]["agent_relevant"], ["ANTHROPIC_API_KEY"])     # clean environment
        self.assertIn("CLAUDE_CODE_MAX_OUTPUT_TOKENS", out)                      # dropped names are reported
        self.assertNotIn(FAKE_ANTHROPIC_KEY, out)

    def test_claude_open_and_policy_block(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("openbench")] + self.CC, self.CCENV)
        s = " ".join(calls[-1]["argv"])
        self.assertNotIn("disallowed_tools", s)
        self.assertIn("--ae CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1", s)
        rc, out, calls = self.run_stages(["--tasks", self.tasks("toolbench")] + self.CC, self.CCENV)
        s = " ".join(calls[-1]["argv"])
        self.assertNotIn("disallowed_tools", s)                       # the policy's coding-agent block opens the web
        self.assertNotIn("records.example.org", s)                    # ... and drops the tool hosts

    def test_claude_refused_combinations(self):
        closed = ["--tasks", self.tasks("closedbench")] + self.CC
        for extra, needle in ((["--ak", "web_search=disabled"], "Codex switch"),
                              (["--ak", "disallowed_tools=WebSearch"], "leaves"),
                              (["--ae", "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=0"], "never switches to another model"),
                              (["--ae", "ANTHROPIC_API_KEY=x"], "never --ae"),
                              (["--ak", "max_turns=5"], "not part of the paper's setting")):
            rc, out, calls = self.run_stages(closed + extra, self.CCENV)
            self.assertNotEqual(rc, 0, extra)
            self.assertEqual(calls, [], extra)
            self.assertIn(needle, out)
        env = {k: v for k, v in self.CCENV.items() if k != "ANTHROPIC_API_KEY"}
        rc, out, calls = self.run_stages(closed, env)
        self.assertEqual(calls, [])
        self.assertIn("ANTHROPIC_API_KEY is not set", out)            # OPENAI_API_KEY does not count

    def test_claude_routed_endpoint_and_mcp(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench")] + self.CC + [
            "--agent-base-url", "http://172.17.0.1:52900/anthropic", "--model", "route-opus", "--small-model", "route-haiku",
            "--extra-allow-host", "172.17.0.1"], self.CCENV)
        s = " ".join(calls[-1]["argv"])
        self.assertEqual(calls[-1]["env"]["ANTHROPIC_BASE_URL"], "http://172.17.0.1:52900/anthropic")
        self.assertIn("ANTHROPIC_DEFAULT_HAIKU_MODEL=route-haiku", s)
        self.assertIn("ANTHROPIC_DEFAULT_OPUS_MODEL=route-opus", s)
        self.assertIn("--allow-agent-host 172.17.0.1", s)
        mcp = os.path.join(self.root, "mcp.json")
        json.dump({"mcpServers": {}}, open(mcp, "w"))
        rc, out, calls = self.run_stages(["--tasks", self.tasks("openbench")] + self.CC + ["--mcp-config", mcp], self.CCENV)
        argv = calls[-1]["argv"]
        self.assertEqual(argv[argv.index("--mcp-config") + 1], mcp)
        for args in (["--tasks", self.tasks("closedbench")] + self.CC + ["--mcp-config", mcp],
                     ["--tasks", self.tasks("openbench"), "--agent", "codex", "--only", "run", "--mcp-config", mcp],
                     ["--tasks", self.tasks("openbench")] + self.CC + ["--mcp-config", mcp + ".missing"]):
            rc, out, calls = self.run_stages(args, self.CCENV)
            self.assertEqual((rc, calls), (2, []), out)

    def test_claude_without_prompt_patch_is_refused(self):
        rc, out, calls = self.run_stages(["--tasks", self.tasks("closedbench")] + self.CC, self.CCENV, patched=False)
        self.assertEqual(calls, [], out)
        self.assertNotEqual(rc, 0)
        self.assertIn("agent preflight failed", out)


if __name__ == "__main__":
    unittest.main()
