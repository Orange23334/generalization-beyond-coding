#!/usr/bin/env python3
"""The coding-agent adapters: documented flags, and reading and classifying a trial. Offline, no model.

    PYTHONPATH=<repository> python3 -m unittest tests.harness.test_adapters      (or pytest)
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from compare import coding_agents  # noqa: E402
from compare.coding_agents.codex import adapter as codex  # noqa: E402
from compare.coding_agents.claude_code import adapter as claude  # noqa: E402
from compare.coding_agents.claude_code import cost as cc_cost, infra as cc_infra  # noqa: E402
from compare.coding_agents.claude_code.trace import ClaudeTrial  # noqa: E402
import make_synthetic_trial as mst  # noqa: E402

MEMBERS = ("NAME", "KEY_ENV", "DEFAULT_VERSION", "DEFAULT_MODEL", "web_setting", "policy_tool_hosts", "allowed_hosts",
           "harbor_args", "host_env", "preflight", "read_trial", "classify", "wrote")


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(obj if isinstance(obj, str) else json.dumps(obj))


def codex_trial(root, name, exc=None, turn_failed=None, answer=None, tokens=(1000, 400, 50)):
    """A Codex trial directory reduced to what the adapter and the lost-trial library read."""
    t = os.path.join(root, name)
    lines = [json.dumps({"type": "thread.started"}),
             json.dumps({"type": "item.completed", "item": {"id": "i0", "type": "agent_message", "text": "working"}}),
             json.dumps({"type": "item.completed", "item": {"id": "i1", "type": "agent_message", "text": "The answer is 7"}})]
    if turn_failed:
        lines.append(json.dumps({"type": "turn.failed", "error": {"message": turn_failed}}))
    write(os.path.join(t, "agent", "codex.txt"), "\n".join(lines) + "\n")
    write(os.path.join(t, "result.json"), {
        "trial_name": name, "task_name": name.split("__")[0],
        "agent_result": {"n_input_tokens": tokens[0], "n_cache_tokens": tokens[1], "n_output_tokens": tokens[2]},
        "verifier_result": {"rewards": {"reward": 1.0}},
        "agent_execution": {"started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:10:00Z"},
        "exception_info": ({"exception_type": exc, "exception_message": ""} if exc else None)})
    if answer is not None:
        write(os.path.join(t, "verifier", "detail.json"), {"answer": answer, "evaluator_record": {"score": 1.0}})
    return t


class Interface(unittest.TestCase):
    def test_registry_and_members(self):
        self.assertEqual(coding_agents.names(), ["claude-code", "codex"])
        self.assertIsNone(coding_agents.get("no-such-agent"))
        for name in coding_agents.names():
            ad = coding_agents.get(name)
            self.assertEqual(ad.NAME, name)
            for m in MEMBERS:
                self.assertTrue(hasattr(ad, m), "%s lacks %s" % (name, m))
        self.assertEqual((codex.KEY_ENV, claude.KEY_ENV), ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"))


class CodexAdapter(unittest.TestCase):
    def test_harbor_args_documented_flags(self):
        aks, aes, notes = codex.harbor_args("openai/gpt-5.6-sol", "medium", codex.DEFAULT_VERSION, "disabled")
        self.assertEqual(aks, ["reasoning_effort=medium", "web_search=disabled", "version=0.149.1"])
        self.assertEqual(aes, [])
        aks, _, _ = codex.harbor_args("openai/gpt-5.6-sol", "medium", "0.149.1", "live")
        self.assertIn("web_search=live", aks)

    def test_caller_values_are_kept(self):
        aks, _, notes = codex.harbor_args("m", "medium", "0.149.1", "disabled",
                                          aks=["version=1.2.3", "reasoning_effort=high", "web_search=live"])
        self.assertEqual(aks, ["version=1.2.3", "reasoning_effort=high", "web_search=live"])
        self.assertEqual(notes, [])
        with self.assertRaises(ValueError):
            codex.harbor_args("m", "medium", "0.149.1", "open_web")

    def test_web_setting_fails_closed(self):
        self.assertEqual(codex.web_setting("b", {"web_mode": "open_web"})[0], "live")
        for pol in ({"web_mode": "none"}, {"web_mode": "corpus_retrieval"}, {"web_mode": "something"}, {}, None):
            self.assertEqual(codex.web_setting("b", pol)[0], "disabled")
        self.assertEqual(codex.web_setting("b", {"web_mode": "none"}, "live")[0], "live")       # explicit override

    def test_allowed_hosts_and_env(self):
        self.assertEqual(codex.allowed_hosts("openai/gpt-5.6-sol", "https://endpoint.example.com/v1")[0],
                         ["endpoint.example.com"])
        old = {k: os.environ.pop(k, None) for k in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL")}
        try:
            self.assertEqual(codex.allowed_hosts("openai/gpt-5.6-sol")[0], ["api.openai.com"])
            self.assertEqual(codex.allowed_hosts("some-route-model")[0], [])
        finally:
            os.environ.update({k: v for k, v in old.items() if v is not None})
        self.assertEqual(codex.host_env(), (None, []))
        self.assertTrue(codex.preflight()[0])

    def test_read_trial_and_classify(self):
        with tempfile.TemporaryDirectory() as td:
            ok = codex_trial(td, "b-00001__aaa", answer={"answer": "7"})
            r = codex.read_trial(ok)
            self.assertEqual(r["answer"], {"answer": "7"})
            self.assertEqual(r["final_message"], "The answer is 7")
            self.assertEqual(r["usage"], {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 50})
            self.assertAlmostEqual(r["cost_usd"], 600 * 10e-6 + 400 * 1e-6 + 50 * 60e-6)
            self.assertEqual(codex.classify(ok)[0], "ok")
            self.assertTrue(codex.wrote(ok) and not claude.wrote(ok))
            self.assertIs(coding_agents.detect(ok), codex)
            self.assertEqual(codex.classify(codex_trial(td, "b-00002__bbb", exc="ApiRateLimitError"))[0], "infra")
            self.assertEqual(codex.classify(codex_trial(td, "b-00003__ccc", exc="NonZeroAgentExitCodeError",
                                                        turn_failed="exceeded retry limit, last status: 429 Too Many Requests"))[0], "infra")
            self.assertEqual(codex.classify(codex_trial(td, "b-00004__ddd", exc="NonZeroAgentExitCodeError",
                                                        turn_failed="context length exceeded"))[0], "ok")
            self.assertEqual(codex.classify(codex_trial(td, "b-00005__eee", exc="AgentTimeoutError"))[0], "ok")
            # a rate limit after the answer file was written: the attempt counts
            self.assertEqual(codex.classify(codex_trial(td, "b-00006__fff", exc="ApiRateLimitError",
                                                        answer={"answer": "7"}))[0], "ok")


class ClaudeAdapter(unittest.TestCase):
    def test_harbor_args_documented_flags(self):
        aks, aes, notes = claude.harbor_args("anthropic/claude-opus-5-5", "medium", claude.DEFAULT_VERSION, "disabled")
        self.assertEqual(aks, ["reasoning_effort=medium", "disallowed_tools=WebSearch,WebFetch", "version=2.1.319"])
        self.assertEqual(aes, ["CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1", "CLAUDE_CODE_EFFORT_LEVEL=medium",
                               "ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-haiku-5-5",
                               "ANTHROPIC_DEFAULT_OPUS_MODEL=claude-opus-5-5",
                               "ANTHROPIC_DEFAULT_SONNET_MODEL=claude-opus-5-5"])
        aks, aes, _ = claude.harbor_args("anthropic/claude-opus-5-5", "medium", "2.1.319", "live")
        self.assertEqual(aks, ["reasoning_effort=medium", "version=2.1.319"])
        with self.assertRaises(ValueError):
            claude.harbor_args("anthropic/claude-opus-5-5", "medium", "2.1.319", "none")

    def test_web_setting_and_policy_block(self):
        pol = {"web_mode": "none", "tool_hosts": ["records.example.org"],
               "direct_agent_arm": {"web_mode": "open_web", "tool_hosts": []}}
        self.assertEqual(claude.web_setting("b", pol)[0], "live")
        self.assertEqual(claude.policy_tool_hosts(pol, False), [])
        self.assertEqual(claude.policy_tool_hosts({"tool_hosts": ["h"]}, False), ["h"])
        self.assertEqual(claude.policy_tool_hosts({"tool_hosts": ["h"]}, True), [])
        for p in ({}, None, {"web_mode": "x"}):
            self.assertEqual(claude.web_setting("b", p)[0], "disabled")

    def test_hosts_and_clean_environment(self):
        self.assertEqual(claude.allowed_hosts("anthropic/claude-opus-5-5")[0], ["api.anthropic.com"])
        self.assertEqual(claude.allowed_hosts("m", "http://172.17.0.1:52900/x")[0], ["172.17.0.1"])
        fake = "sk-ant-" + "t" * 20
        env, notes = claude.host_env(environ={"PATH": "/bin", "ANTHROPIC_API_KEY": fake, "OPENAI_API_KEY": "x",
                                              "CLAUDE_CODE_MAX_TURNS": "3", "DOCKER_HOST": "unix:///x", "RANDOM_VAR": "1"})
        self.assertEqual(env, {"PATH": "/bin", "ANTHROPIC_API_KEY": fake, "DOCKER_HOST": "unix:///x",
                               "PYTHON_DOTENV_DISABLED": "1"})
        self.assertIn("CLAUDE_CODE_MAX_TURNS", notes[0])
        self.assertNotIn(fake, notes[0])

    def test_read_trial_classify_and_cost(self):
        with tempfile.TemporaryDirectory() as td:
            ok = mst.build(os.path.join(td, "b-00001__x"), final="The answer is B",
                           tools=[("Bash", {"command": "ls"}, "out", False)])
            write(os.path.join(ok, "result.json"), {"trial_name": "b-00001__x", "exception_info": None})
            write(os.path.join(ok, "verifier", "detail.json"), {"answer": {"answer": "B"}})
            r = claude.read_trial(ok)
            self.assertEqual((r["answer"], r["final_message"]), ({"answer": "B"}, "The answer is B"))
            # list price: 5 input, 1,000 cache write (5 min), 2,000 cache read, 50 output on claude-opus-5-5
            self.assertAlmostEqual(r["list_usd"], (5 * 4 + 1000 * 5 + 2000 * 0.2 + 50 * 20) * 1e-6, places=9)
            self.assertAlmostEqual(r["cost_usd"], ((5 + 1000) * 4 + 2000 * 0.4 + 50 * 20) * 1e-6, places=9)
            self.assertEqual(claude.classify(ok)[0], "ok")
            self.assertIs(coding_agents.detect(ok), claude)

            ran = {"started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:15:00Z"}
            refused = mst.build(os.path.join(td, "b-00002__x"), final="", refusal=True)
            write(os.path.join(refused, "result.json"), {"trial_name": "b-00002__x", "exception_info": None})
            self.assertEqual(claude.classify(refused)[0], "ok")            # a refusal is the agent's attempt
            self.assertEqual(cc_infra.classify(refused)[0], "result")

            other = mst.build(os.path.join(td, "b-00003__x"), final="B", fallback_model="claude-opus-5")
            write(os.path.join(other, "result.json"), {"trial_name": "b-00003__x", "exception_info": None})
            v, why = claude.classify(other)
            self.assertEqual(v, "infra")
            self.assertTrue(why.startswith("another model answered"))

            lost = mst.build(os.path.join(td, "b-00004__x"), final="x", retries=[529], tools=[("Bash", {"command": "ls"}, "o", False)])
            write(os.path.join(lost, "result.json"), {"trial_name": "b-00004__x", "agent_execution": ran,
                                                      "exception_info": {"exception_type": "AgentTimeoutError"}})
            self.assertEqual(claude.classify(lost)[0], "infra")
            # the same timeout after the answer file was written: the attempt counts
            write(os.path.join(lost, "verifier", "detail.json"), {"answer": {"answer": "B"}})
            self.assertEqual(claude.classify(lost)[0], "ok")
            self.assertEqual(cc_infra.classify(lost)[0], "result")

            unstarted = mst.build(os.path.join(td, "b-00006__x"), final="")
            write(os.path.join(unstarted, "result.json"), {"trial_name": "b-00006__x",
                                                           "exception_info": {"exception_type": "RuntimeError"}})
            self.assertEqual(claude.classify(unstarted)[0], "infra")      # ended before the agent phase began

            silent = mst.build(os.path.join(td, "b-00005__x"), final="I think it is B")
            write(os.path.join(silent, "result.json"), {"trial_name": "b-00005__x", "exception_info": None})
            v, why = claude.classify(silent)
            self.assertEqual(v, "ok")                                     # a give-up counts as it is
            self.assertTrue(why.startswith("no exception"))

            ct = ClaudeTrial(ok)
            self.assertEqual((len(ct.tool_calls), ct.models_seen, ct.refused), (1, ["claude-opus-5-5"], False))
            with self.assertRaises(cc_cost.UnknownModel):
                cc_cost.canonical("some-unknown-model")

    def test_check_trials_cli(self):
        with tempfile.TemporaryDirectory() as td:
            task = os.path.join(td, "tasks", "sstqa_zh-00006")
            write(os.path.join(task, "instruction.md"), "Question?")
            job = os.path.join(td, "job")
            for i, kw in enumerate(({}, {"fallback_model": "claude-opus-5"})):
                t = mst.build(os.path.join(job, "sstqa_zh-0000%d__x" % i), final="B", prompt="Question?",
                              web_tools_allowed=False, tools=[("Bash", {"command": "ls"}, "o", False)], **kw)
                write(os.path.join(t, "result.json"), {
                    "trial_name": "t%d" % i, "config": {"task": {"path": task}, "agent": {
                        "name": "claude-code", "env": {"CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1"}}},
                    "verifier_result": {"rewards": {"reward": 1.0}}, "exception_info": None})
            out = os.path.join(td, "checks.json")
            p = subprocess.run([sys.executable, "-m", "compare.coding_agents.claude_code.check_trials", "--benchmark",
                                "sstqa_zh", "--job", job, "--smoke", "--json", out], cwd=td, capture_output=True, text=True,
                               env=dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
            recs = json.load(open(out))["trials"]
            self.assertEqual([k for k, v in recs[0]["checks"].items() if v is False], [])
            self.assertIn("no_refusal_fallback", [k for k, v in recs[1]["checks"].items() if v is False])
            self.assertEqual(recs[1]["infra"][0], "infra")


if __name__ == "__main__":
    unittest.main()
