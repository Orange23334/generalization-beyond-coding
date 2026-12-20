#!/usr/bin/env python3
"""Offline tests of the page tools: build, the two importers and the server.

    python3 monitor/web/tests/test_web.py

Standard library only. The tests work on a small synthetic data folder in a temporary directory and
talk to the server on a loopback port chosen by the system; nothing outside that directory is read
or written and nothing leaves the machine.
"""
import http.client
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB))
sys.path.insert(0, str(WEB / "tools"))
import build            # noqa: E402
import import_page      # noqa: E402
import serve            # noqa: E402

SHELL = "<title>t</title><script>\nconst DATA = /*__DATA__*/;\nconst CAND = /*__CAND__*/null;\n</script>\n"
BENCHMARKS = [
    {"name": "Zeta set (v2)", "short": "Zeta", "rows": [{"m": "A", "s": "1.0", "st": "clean"}]},
    {"name": "alpha", "short": "alpha", "rows": [{"m": "B </script> <!-- x", "s": "2", "st": "refuted"},
                                                 {"m": "C é", "s": "3", "st": "unverified"}]},
]
CAND = {"benchmarks": [{"name": "alpha", "rows": []}], "n_pairs": 0}


def run_tool(name, *args):
    return subprocess.run([sys.executable, "-I", str(WEB / "tools" / name), *map(str, args)],
                          capture_output=True, text=True)


class BuildAndImport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "shell.html").write_text(SHELL, encoding="utf-8")
        (self.d / "payload.json").write_text(json.dumps(BENCHMARKS, ensure_ascii=False), encoding="utf-8")
        (self.d / "cand.json").write_text(json.dumps(CAND), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_file_key(self):
        self.assertEqual(build.file_key("Zeta set (v2)"), "Zeta_set_v2_.json")
        self.assertEqual(len(build.file_key("x" * 200)), 60 + len(".json"))

    def test_payload_to_page_and_back(self):
        r = run_tool("import_payload.py", "--payload", self.d / "payload.json",
                     "--candidates", self.d / "cand.json", "--out", self.d / "data")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("2 benchmarks, 3 rows", r.stdout)
        names = sorted(p.name for p in (self.d / "data" / "benchmarks").glob("*.json"))
        self.assertEqual(names, ["Zeta_set_v2_.json", "alpha.json"])
        benchmarks, cand = build.load_data(self.d / "data")
        self.assertEqual([b["name"] for b in benchmarks], ["Zeta set (v2)", "alpha"])     # file-name order
        self.assertEqual(cand, CAND)
        page = build.render(SHELL, benchmarks, cand)
        self.assertEqual(page.count("</script"), 1)             # the payload cannot close the element
        self.assertNotIn("<!--", page)
        shell, b2, c2 = import_page.split_page(page)
        self.assertEqual((shell, b2, c2), (SHELL, benchmarks, cand))
        build.write_text(self.d / "page.html", page)
        r = run_tool("import_page.py", self.d / "page.html", "--shell", self.d / "rt" / "shell.html",
                     "--data", self.d / "rt" / "data")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("byte for byte", r.stdout)
        for p in (self.d / "data" / "benchmarks").glob("*.json"):       # both importers write the same files
            self.assertEqual(p.read_bytes(), (self.d / "rt" / "data" / "benchmarks" / p.name).read_bytes())

    def test_page_without_candidates(self):
        benchmarks = sorted(BENCHMARKS, key=lambda b: build.file_key(b["name"]))
        page = build.render(SHELL, benchmarks, None)
        self.assertIn(build.CAND_MARK, page)
        self.assertEqual(import_page.split_page(page), (SHELL, benchmarks, None))

    def test_payload_refusals(self):
        for bad in ({"name": "x"}, [], [{"rows": []}], [{"name": "A b"}, {"name": "A-b"}],
                    [{"name": "Ab"}, {"name": "aB"}]):
            (self.d / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
            r = run_tool("import_payload.py", "--payload", self.d / "bad.json", "--out", self.d / "none")
            self.assertNotEqual(r.returncode, 0, bad)
            self.assertFalse((self.d / "none").exists(), bad)

    def test_build_refuses_misnamed_file(self):
        bdir = self.d / "data" / "benchmarks"
        bdir.mkdir(parents=True)
        (bdir / "wrong.json").write_text(json.dumps(BENCHMARKS[1]), encoding="utf-8")
        with self.assertRaises(SystemExit):
            build.load_data(self.d / "data")


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "page").mkdir()
        (d / "page" / "monitor.html").write_text("<p>page</p>", encoding="utf-8")
        (d / "page" / "secret.txt").write_text("not served", encoding="utf-8")
        serve.PAGE = d / "page" / "monitor.html"
        serve.STORE = d / "stores" / "comments.json"
        serve.STARS = d / "stores" / "stars.json"
        serve.PREFIX = "/review"
        serve._recent.clear()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        data = None if body is None else json.dumps(body).encode()
        c.request(method, path, body=data, headers=headers or {})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw

    def test_page_and_allowlist(self):
        for path in ("/", "/review", "/review/", "/index.html", "/monitor.html"):
            status, raw = self.call("GET", path)
            self.assertEqual((status, raw), (200, b"<p>page</p>"), path)
        for path in ("/secret.txt", "/other", "/stores/comments.json"):
            self.assertEqual(self.call("GET", path)[0], 404, path)

    def test_comment_resolve_and_stars(self):
        self.assertEqual(json.loads(self.call("GET", "/api/comments")[1]), {"comments": []})
        status, raw = self.call("POST", "/review/api/comments",
                                {"text": "wrong number", "author": "tester", "benchmark": "alpha", "row": "alpha|B|p1"})
        self.assertEqual(status, 200)
        c = json.loads(raw)["comment"]
        self.assertEqual((c["author"], c["benchmark"], c["row"], c["resolved"]), ("tester", "alpha", "alpha|B|p1", False))
        self.assertEqual(json.loads(serve.STORE.read_text(encoding="utf-8"))[0]["text"], "wrong number")
        status, raw = self.call("POST", "/api/comments/resolve", {"id": c["id"], "author": "tester"})
        self.assertTrue(json.loads(raw)["comment"]["resolved"])
        self.assertEqual(self.call("POST", "/api/comments", {"text": "   "})[0], 400)
        self.assertEqual(self.call("POST", "/api/comments/resolve", {"id": "none"})[0], 404)

        self.assertEqual(json.loads(self.call("GET", "/api/stars")[1]), {"benchmarks": [], "methods": [], "at": None})
        status, raw = self.call("POST", "/api/stars", {"benchmarks": ["b", "a", "a"], "methods": ["m"],
                                                       "moved": [["a", "pending"], ["a", "elsewhere"]]})
        self.assertEqual(status, 200)
        stars = json.loads(self.call("GET", "/api/stars")[1])
        self.assertEqual((stars["benchmarks"], stars["methods"], stars["moved"]), (["a", "b"], ["m"], [["a", "pending"]]))

    def test_unreadable_store_is_not_overwritten(self):
        serve.STORE.parent.mkdir(parents=True)
        serve.STORE.write_text('[{"id": "kept"},', encoding="utf-8")
        serve.STARS.write_text('"not an object"', encoding="utf-8")
        serve.create_if_missing(serve.STORE, list)                      # exists: left alone
        self.assertEqual(self.call("POST", "/api/comments", {"text": "x"})[0], 500)
        self.assertEqual(self.call("GET", "/api/comments")[0], 500)
        self.assertEqual(self.call("POST", "/api/stars", {"benchmarks": ["a"]})[0], 500)
        self.assertEqual(serve.STORE.read_text(encoding="utf-8"), '[{"id": "kept"},')
        self.assertEqual(serve.STARS.read_text(encoding="utf-8"), '"not an object"')

    def test_missing_store_is_created_empty(self):
        serve.create_if_missing(serve.STORE, list)
        serve.create_if_missing(serve.STARS, dict)
        self.assertEqual(json.loads(serve.STORE.read_text(encoding="utf-8")), [])
        self.assertEqual(json.loads(serve.STARS.read_text(encoding="utf-8")), {})

    def test_bad_requests(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest("POST", "/api/comments")
        c.putheader("Content-Length", "-1")
        c.endheaders()
        r = c.getresponse()
        self.assertEqual(r.status, 400)
        self.assertIn("negative Content-Length", r.read().decode())
        c.close()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest("POST", "/api/comments")
        c.putheader("Content-Length", str(serve.MAX_BODY + 1))
        c.endheaders()
        self.assertEqual(c.getresponse().status, 413)
        c.close()
        self.assertEqual(self.call("POST", "/elsewhere", {})[0], 404)
        self.assertFalse(serve.STORE.exists())


if __name__ == "__main__":
    unittest.main()
