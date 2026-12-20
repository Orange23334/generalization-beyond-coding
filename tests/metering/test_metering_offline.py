"""Offline tests of the metering layer: no model endpoint, no key, nothing leaves the machine.

    python3 -m unittest discover -s tests/metering -p "test_*.py" -v      (from the repository root)

The first three tests run the self-test scripts of the layer as they are (each prints its own
PASS/FAIL lines and exits non-zero on a failure). The others check that the example price file
agrees with the meter's built-in table, that a meter behind the egress proxy forwards and logs a
call to a local dummy upstream, and that probe.sh wraps a command in both.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
METERING = os.path.join(REPO, "compare", "metering")
REPLY = {"id": "r1", "model": "dummy-model",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
         "usage": {"prompt_tokens": 11, "completion_tokens": 3}}


class Upstream(BaseHTTPRequestHandler):
    """A dummy model endpoint: every POST gets the same chat-completions body."""
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        Upstream.seen.append(self.path)
        data = json.dumps(REPLY).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_port(port, proc, secs=20):
    t = time.time()
    while time.time() - t < secs:
        if proc.poll() is not None:
            return False
        try:
            socket.create_connection(("127.0.0.1", port), 0.5).close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


def read_jsonl(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_text(path):
    if not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def clean_env(**extra):
    """The caller's environment without proxy settings and meter switches, plus `extra`."""
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ("http_proxy", "https_proxy", "no_proxy", "all_proxy")
           and not k.startswith("METER_")}
    env.update(extra)
    return env


def run_script(args, **env):
    return subprocess.run([sys.executable, "-I", "-B"] + args, capture_output=True, text=True,
                          env=clean_env(**env), timeout=300)


class SelfTests(unittest.TestCase):
    def test_gates_selftest(self):
        p = run_script([os.path.join(METERING, "gates.py"), "--selftest"])
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-2000:])

    def test_meter_selftest(self):
        p = run_script([os.path.join(HERE, "meter_selftest.py")])
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-2000:])
        self.assertIn("ALL PASS", p.stdout)

    def test_meter_body_capture_selftest(self):
        # The free-space floor is switched off for the default-on check so that the test does not
        # depend on the disk it runs on; the guard case sets its own floor.
        out = tempfile.mkdtemp(prefix="meter_body_test_")
        try:
            p = run_script([os.path.join(HERE, "meter_body_capture_selftest.py")],
                           MBT_OUT=out, METER_BODY_MIN_FREE_GB="0")
            self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-2000:])
        finally:
            shutil.rmtree(out, ignore_errors=True)


class Prices(unittest.TestCase):
    def test_example_prices_match_builtin_table(self):
        sys.path.insert(0, METERING)
        try:
            import usage_meter
        finally:
            sys.path.pop(0)
        with open(os.path.join(METERING, "prices.example.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        table = {k: (v["input"], v["output"]) for k, v in doc["models"].items()}
        self.assertEqual(table, dict(usage_meter.GATEWAY_PRICES_PER_1M))

    def test_prices_file_overrides_the_table(self):
        work = tempfile.mkdtemp(prefix="meter_prices_test_")
        try:
            log = os.path.join(work, "usage.jsonl")
            with open(log, "w") as fh:
                fh.write(json.dumps({"model": "my-model", "status": 200, "latency_s": 1.0,
                                     "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}}) + "\n")
            prices = os.path.join(work, "prices.json")
            with open(prices, "w") as fh:
                json.dump({"models": {"my-model": {"input": 2.0, "output": 8.0}}}, fh)
            meter = os.path.join(METERING, "usage_meter.py")
            listed = json.loads(run_script([meter, "--summary", log, "--prices", prices]).stdout)
            unlisted = json.loads(run_script([meter, "--summary", log]).stdout)
            self.assertEqual(listed["cost_usd"], 2.0)
            self.assertEqual(listed["unpriced_models_at_sol_rate"], [])
            self.assertEqual(unlisted["unpriced_models_at_sol_rate"], ["my-model"])
        finally:
            shutil.rmtree(work, ignore_errors=True)


class MeterBehindProxy(unittest.TestCase):
    """The pair as probe.sh starts it: the meter dials the upstream through the egress proxy."""

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix="meter_proxy_test_")
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.up = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
            if p.stdout:
                p.stdout.close()
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.work, ignore_errors=True)

    def start(self, args, **env):
        p = subprocess.Popen([sys.executable, "-I", "-B"] + args, env=clean_env(**env),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.procs.append(p)
        return p

    def test_forwards_and_logs(self):
        pp, mp = free_port(), free_port()
        egress = os.path.join(self.work, "egress.jsonl")
        usage = os.path.join(self.work, "usage.jsonl")
        proxy = self.start([os.path.join(METERING, "egress_proxy.py"), "--allow", f"127.0.0.1:{self.up}",
                            "--port", str(pp), "--log", egress])
        self.assertTrue(wait_port(pp, proxy), "the proxy did not come up")
        meter = self.start([os.path.join(METERING, "usage_meter.py"), "--upstream", f"http://127.0.0.1:{self.up}",
                            "--port", str(mp), "--log", usage, "--label", "test/pair"],
                           HTTPS_PROXY=f"http://127.0.0.1:{pp}")
        self.assertTrue(wait_port(mp, meter), "the meter did not come up")

        fake_key = "sk-" + "x" * 24
        req = urllib.request.Request(
            f"http://127.0.0.1:{mp}/v1/chat/completions",
            data=json.dumps({"model": "dummy-model", "reasoning_effort": "medium",
                             "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + fake_key})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        body = json.loads(opener.open(req, timeout=20).read())
        self.assertEqual(body["id"], "r1")
        self.assertIn("/v1/chat/completions", Upstream.seen)
        time.sleep(0.5)

        recs = read_jsonl(usage)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["status"], 200)
        self.assertEqual(recs[0]["usage"], REPLY["usage"])
        self.assertEqual(recs[0]["req_params"]["reasoning_effort"], "medium")
        attempts = read_jsonl(egress)
        self.assertTrue(any(a.get("host") == "127.0.0.1" and a.get("port") == self.up and a.get("allowed")
                            for a in attempts), attempts)
        policy = read_jsonl(os.path.join(self.work, "egress.policy.jsonl"))
        self.assertEqual(policy[0]["mode"], "allowlist")
        for name in os.listdir(self.work):
            self.assertNotIn(fake_key, read_text(os.path.join(self.work, name)), name)

    def test_proxy_refuses_an_unlisted_host(self):
        pp = free_port()
        egress = os.path.join(self.work, "egress.jsonl")
        proxy = self.start([os.path.join(METERING, "egress_proxy.py"), "--allow", "allowed.invalid",
                            "--port", str(pp), "--log", egress])
        self.assertTrue(wait_port(pp, proxy), "the proxy did not come up")
        s = socket.create_connection(("127.0.0.1", pp), 5)
        s.sendall(f"CONNECT 127.0.0.1:{self.up} HTTP/1.1\r\nHost: 127.0.0.1:{self.up}\r\n\r\n".encode())
        reply = s.recv(4096).decode("latin-1")
        s.close()
        self.assertTrue(reply.startswith("HTTP/1.1 403"), reply)
        self.assertIn("X-Egress-Policy", reply)
        time.sleep(0.3)
        attempts = read_jsonl(egress)
        self.assertTrue(attempts and attempts[-1]["allowed"] is False)


class ProbeWrapper(unittest.TestCase):
    """probe.sh end to end against a dummy upstream, for the first benchmark that has a run policy."""

    def test_probe_runs_a_command_behind_meter_and_proxy(self):
        if not (shutil.which("bash") and shutil.which("ss")):
            self.skipTest("bash and ss are needed")
        bench = os.path.join(REPO, "benchmarks")
        slugs = sorted(d for d in (os.listdir(bench) if os.path.isdir(bench) else [])
                       if os.path.isfile(os.path.join(bench, d, "run_policy.json")))
        if not slugs:
            self.skipTest("no benchmarks/<slug>/run_policy.json in this checkout")
        slug = slugs[0]
        work = tempfile.mkdtemp(prefix="probe_test_")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        client = ("import json,os,urllib.request as u;"
                  "r=u.Request(os.environ['OPENAI_BASE_URL']+'/chat/completions',"
                  "data=json.dumps({'model':'dummy-model','messages':[]}).encode(),"
                  "headers={'Content-Type':'application/json'});"
                  "print('REPLY',json.loads(u.urlopen(r,timeout=20).read())['id'],os.environ['OPENAI_BASE_URL'])")
        try:
            p = subprocess.run(
                ["bash", os.path.join(METERING, "probe.sh"), slug, "selftest", "",
                 f'"{sys.executable}" -c "{client}"'],
                capture_output=True, text=True, timeout=120,
                env=clean_env(COMPARE_WORK=work, OPENAI_BASE_URL=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                              OPENAI_API_KEY="sk-" + "x" * 24))
            run = os.path.join(work, "runs", slug, "selftest")
            out = read_text(os.path.join(run, "probe.out"))
            self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:] + out[-2000:])
            self.assertRegex(out, r"REPLY r1 http://127\.0\.0\.1:\d+/v1\b")
            recs = read_jsonl(os.path.join(run, "usage.jsonl"))
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["path"], "/v1/chat/completions")
            self.assertEqual(recs[0]["label"], f"{slug}/selftest")
            self.assertTrue(os.path.isfile(os.path.join(run, "egress.policy.jsonl")))
            self.assertIn("'calls': 1", p.stdout)
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
