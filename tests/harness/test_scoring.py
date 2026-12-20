#!/usr/bin/env python3
"""Lost-trial rule, score merge, aggregate, usability facts and the web-search audit on synthetic jobs.

Offline: the jobs are written by the test, the benchmark's evaluator is a ten-line stand-in, and no judge
is called.

    PYTHONPATH=<repository> python3 -m unittest tests.harness.test_scoring      (or pytest)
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

from compare.harness.rerun import lib, lib_meter  # noqa: E402
from test_adapters import write  # noqa: E402

EVALUATOR = '''
def evaluate(workspace, answer, gold, instance_index=None):
    ok = str((answer or {}).get("answer")) == str(gold.get("answer"))
    return {"score": 1.0 if ok else 0.0, "correct": ok, "detail": "graded"}


def aggregate(records):
    n = len(records)
    return {"score": round(100.0 * sum(r["score"] for r in records) / n, 4) if n else None,
            "metrics": {"official_metric": "accuracy", "accuracy": sum(r["score"] for r in records) / n if n else None, "n": n}}
'''
TASK_TOML = '[task]\nname = "{name}"\n\n[agent]\ntimeout_sec = 900.0\nnetwork_mode = "{net}"\n'


def make_tasks(root, slug, n, net="allowlist", gold="the distinctive gold answer"):
    for i in range(n):
        t = os.path.join(root, "tasks", slug, "%s-%05d" % (slug, i))
        write(os.path.join(t, "task.toml"), TASK_TOML.format(name=os.path.basename(t), net=net))
        write(os.path.join(t, "tests", "evaluator.py"), EVALUATOR)
        write(os.path.join(t, "tests", "gold.json"), {"answer": gold})
        write(os.path.join(t, "tests", "meta.json"), {"benchmark": slug, "instance": i})
    return os.path.join(root, "tasks", slug)


def make_trial(root, job, slug, i, score=None, exc=None, turn_failed=None, said="", started=None, finished=None, tag="x",
               answer=None, agent_ran=True):
    """One Codex trial: result.json, verifier record (when scored), agent/codex.txt.

    `answer` is what the verifier read from /workspace/answer.json (default {"answer": "a"} on a scored trial;
    {} means no answer file). `agent_ran=False` writes a trial that ended before Harbor began the agent phase.
    """
    name = "%s-%05d__%s" % (slug, i, tag)
    t = os.path.join(root, "jobs", job, name)
    res = {"trial_name": name, "task_name": "%s-%05d" % (slug, i),
           "config": {"task": {"path": os.path.join(root, "tasks", slug, "%s-%05d" % (slug, i))}, "agents": [{"name": "codex"}]},
           "agent_result": {"n_input_tokens": 1000, "n_cache_tokens": 0, "n_output_tokens": 100},
           "verifier_result": {"rewards": {"reward": score}} if score is not None else None,
           "exception_info": {"exception_type": exc, "exception_message": ""} if exc else None}
    if started:
        res["agent_execution"] = {"started_at": started, "finished_at": finished}
    elif agent_ran:
        res["agent_execution"] = {"started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:10:00Z"}
    write(os.path.join(t, "result.json"), res)
    lines = [json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": said or "done"}})]
    if turn_failed:
        lines.append(json.dumps({"type": "turn.failed", "error": {"message": turn_failed}}))
    write(os.path.join(t, "agent", "codex.txt"), "\n".join(lines) + "\n")
    if score is not None:
        write(os.path.join(t, "verifier", "detail.json"), {
            "benchmark": slug, "instance": i, "reward": score, "answer": {"answer": "a"} if answer is None else answer,
            "evaluator_record": {"score": score, "correct": bool(score), "detail": "graded"}})
        write(os.path.join(t, "verifier", "meta.json"), {"benchmark": slug, "instance": i})
    return t


def run_module(mod, args, cwd, extra_env=None):
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": REPO, "PYTHONDONTWRITEBYTECODE": "1",
           "COMPARE_WORK": os.path.join(cwd, "work")}
    env.update(extra_env or {})
    p = subprocess.run([sys.executable, "-m", mod] + args, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


class Rerun(unittest.TestCase):
    def test_infra_rule_and_first_trial_counts(self):
        with tempfile.TemporaryDirectory() as td:
            tasks = make_tasks(td, "bench", 4)
            # first job: 0 right, 1 wrong, 2 lost to a rate limit before any answer (Harbor still wrote a zero),
            # 3 lost at agent setup
            make_trial(td, "j1", "bench", 0, score=1.0)
            make_trial(td, "j1", "bench", 1, score=0.0)
            lost = make_trial(td, "j1", "bench", 2, score=0.0, exc="NonZeroAgentExitCodeError", answer={},
                              turn_failed="exceeded retry limit, last status: 429 Too Many Requests")
            make_trial(td, "j1", "bench", 3, exc="AgentSetupTimeoutError", agent_ran=False)
            own = make_trial(td, "j1x", "bench", 0, score=0.0, exc="NonZeroAgentExitCodeError", turn_failed="context too long")
            # second job: the lost trials run again (2 now right, 3 lost again); a second attempt at 1 is ignored
            make_trial(td, "j2", "bench", 2, score=1.0, tag="y")
            make_trial(td, "j2", "bench", 3, exc="ApiRateLimitError", tag="y")
            make_trial(td, "j2", "bench", 1, score=1.0, tag="y")
            self.assertTrue(lib.is_infra(json.load(open(lost + "/result.json")), lost))
            self.assertFalse(lib.is_infra(json.load(open(own + "/result.json")), own))
            rc, out = run_module("compare.harness.rerun.lib", ["infra", os.path.join(td, "jobs", "j1")], td)
            self.assertEqual(out.split(), ["bench-00002", "bench-00003"])
            rc, out = run_module("compare.harness.rerun.lib", ["summary", os.path.join(td, "jobs", "j1")], td)
            self.assertIn("trials=4 clean=2 infra=2", out)
            ids = os.path.join(td, "ids.txt")
            write(ids, "bench-00002\nbench-00003\n")
            rc, out = run_module("compare.harness.rerun.lib", ["subset", tasks, os.path.join(td, "tasks", "_r1"), ids], td)
            self.assertEqual(sorted(os.listdir(os.path.join(td, "tasks", "_r1"))), ["bench-00002", "bench-00003"])
            merged = os.path.join(td, "merged.json")
            rc, out = run_module("compare.harness.rerun.merge_scores", ["--tasks", tasks, "--jobs", os.path.join(td, "jobs", "j1"),
                                                                       os.path.join(td, "jobs", "j2"), "--out", merged], td)
            self.assertEqual(rc, 0, out)
            m = json.load(open(merged))
            self.assertEqual((m["n_counted"], m["n_counted_from_rerun_jobs"]), (3, 1))
            self.assertEqual(m["tasks_lost_to_infrastructure_every_attempt"], ["bench-00003"])     # never scored as zero
            self.assertEqual(m["tasks_with_extra_attempts_ignored"], ["bench-00001"])              # the first attempt counts
            self.assertAlmostEqual(m["aggregate"]["score"], 66.6667)                                # 2 of the 3 counted
            self.assertEqual([p["infra"] for p in m["per_job"]], [2, 1])
            self.assertAlmostEqual(m["cost_usd_all_attempts_codex_tariff"], round(7 * (1000 * 10e-6 + 100 * 60e-6), 2))

    def test_an_answer_delivered_is_never_lost(self):
        with tempfile.TemporaryDirectory() as td:
            # a rate limit ended the trial after the answer file was written: the attempt counts
            done = make_trial(td, "j", "bench", 0, score=0.0, exc="ApiRateLimitError", answer={"answer": "b"})
            self.assertFalse(lib.is_infra(json.load(open(done + "/result.json")), done))
            # the same error without an answer file: the attempt never happened
            gone = make_trial(td, "j", "bench", 1, score=0.0, exc="ApiRateLimitError", answer={})
            self.assertTrue(lib.is_infra(json.load(open(gone + "/result.json")), gone))
            # any exception before the agent phase began (here a failed image build) is lost
            build = make_trial(td, "j", "bench", 2, exc="RuntimeError", agent_ran=False)
            self.assertTrue(lib.is_infra(json.load(open(build + "/result.json")), build))
            # the same exception type after the agent ran is the agent's outcome
            own = make_trial(td, "j", "bench", 3, exc="RuntimeError")
            self.assertFalse(lib.is_infra(json.load(open(own + "/result.json")), own))

    def test_timeout_during_a_rate_limit_wait(self):
        with tempfile.TemporaryDirectory() as td:
            make_trial(td, "j", "bench", 0, exc="AgentTimeoutError", started="2026-01-01T00:00:00Z", finished="2026-01-01T00:15:00Z")
            make_trial(td, "j", "bench", 1, exc="AgentTimeoutError", started="2026-01-01T01:00:00Z", finished="2026-01-01T01:15:00Z")
            # inside the waiting window too, but its answer file was written before the timeout: it counts
            make_trial(td, "j", "bench", 2, score=0.0, exc="AgentTimeoutError", answer={"answer": "b"},
                       started="2026-01-01T00:00:00Z", finished="2026-01-01T00:15:00Z")
            log = os.path.join(td, "usage.jsonl")
            write(log, json.dumps({"ts": "2026-01-01T00:10:00Z", "retries_429": 2, "latency_s": 90, "wait_429_s": 60}) + "\n")
            got = dict(lib_meter.classify(os.path.join(td, "jobs", "j"), log))
            self.assertEqual(list(got), ["bench-00000"])


class Aggregate(unittest.TestCase):
    def test_headline_from_the_benchmarks_own_aggregate(self):
        with tempfile.TemporaryDirectory() as td:
            make_tasks(td, "bench", 3, net="public")
            make_trial(td, "j", "bench", 0, score=1.0)
            make_trial(td, "j", "bench", 1, score=0.0, said="I found: the distinctive gold answer")
            make_trial(td, "j", "bench", 2, exc="AgentTimeoutError")
            write(os.path.join(td, "jobs", "j", "result.json"), {"n_total_trials": 4})
            out_json = os.path.join(td, "agg.json")
            rc, out = run_module("compare.harness.aggregate", [os.path.join(td, "jobs", "j"), "--json", out_json], td)
            self.assertEqual(rc, 0, out)
            e = json.load(open(out_json))["bench"]
            self.assertEqual((e["n_trials"], e["n_scored"], e["mean_reward"]), (3, 2, 0.5))
            self.assertEqual(e["headline"]["score"], 50.0)
            self.assertEqual(e["headline_note"], "computed by the benchmark's own aggregate()")
            self.assertEqual([x["trial"] for x in e["gold_in_transcript"]], ["bench-00001__x"])   # web-open task: scanned
            self.assertIn("1 planned trial(s) produced no directory at all", out)
            self.assertIn("RUN INCOMPLETE", out)


class UsabilityAndAudit(unittest.TestCase):
    def test_trial_facts_and_judge_settings_from_the_environment(self):
        from compare.harness import usability
        with tempfile.TemporaryDirectory() as td:
            t = make_trial(td, "j", "bench", 0, score=1.0)
            write(os.path.join(t, "agent", "trajectory.json"), {"steps": [{"tool_calls": [{}, {}]}, {"message": "m"}]})
            f = usability.trial_facts(t)
            self.assertEqual((f["tool_calls"], f["tool_calls_estimated"], f["detail"], f["reward"]), (2, False, "graded", 1.0))
            f = usability.trial_facts(make_trial(td, "j", "bench", 1, score=0.0))
            self.assertTrue(f["tool_calls_estimated"])
        old = {k: os.environ.pop(k, None) for k in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE", "OPENAI_API_KEY")}
        try:
            self.assertEqual(usability._judge_endpoint(), (None, None, "OPENAI_BASE_URL is not set"))
            os.environ["OPENAI_BASE_URL"] = "https://endpoint.example.com/v1"
            self.assertEqual(usability._judge_endpoint()[2], "no key: OPENAI_API_KEY is not set")
            os.environ["OPENAI_API_KEY"] = "sk-" + "t" * 20
            self.assertEqual(usability._judge_endpoint()[:2], ("https://endpoint.example.com/v1", "sk-" + "t" * 20))
        finally:
            for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY"):
                os.environ.pop(k, None)
            os.environ.update({k: v for k, v in old.items() if v is not None})

    def test_web_search_audit(self):
        with tempfile.TemporaryDirectory() as td:
            for slug, mode in (("closedb", "none"), ("openb", "open_web")):
                write(os.path.join(td, "benchmarks", slug, "run_policy.json"), {"web_mode": mode})
                t = make_trial(td, "job_" + slug, slug, 1, score=0.0)
                with open(os.path.join(t, "agent", "codex.txt"), "a") as fh:
                    fh.write(json.dumps({"type": "item.completed", "item": {"type": "web_search", "query": "the question"}}) + "\n")
                write(os.path.join(td, "jobs", "job_" + slug, "config.json"), {"agents": [{"name": "codex"}]})
            rc, out = run_module("compare.harness.audit_web_search", ["--jobs", os.path.join(td, "jobs"), "--specs",
                                                                     os.path.join(td, "benchmarks"), "--show-queries"], td)
            self.assertEqual(rc, 2, out)
            self.assertIn("ALLOWED -- web_mode is open_web", out)
            self.assertIn("AGAINST POLICY (1)", out)
            self.assertIn("closedb", out.split("AGAINST POLICY")[1])


if __name__ == "__main__":
    unittest.main()
