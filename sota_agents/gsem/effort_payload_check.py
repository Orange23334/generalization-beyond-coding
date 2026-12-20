"""Check, without any model call, that reasoning_effort is on the wire at all three GSEM call sites.

Every request goes to a capture server on this machine's loopback that answers a valid chat
completion and records what was posted.

  1. src/phase3/retrieval/agent.py::call_llm          the traversal LLM (patches 0001, 0005, 0006)
  2. src/phase3/retrieval/find_start_two_stage.py     _EntityExtractor's ChatOpenAI (patches 0005, 0006)
  3. gsem_run.py                                      the answering ChatOpenAI
Site 3 is built inside main() and cannot be imported on its own, so its two source lines are
asserted and then rebuilt here verbatim, which also proves that the installed langchain_openai
forwards the keyword instead of dropping it. Unset and explicitly empty both mean medium, and the
parameter is always sent; both cases are checked.

    <agent python> effort_payload_check.py <gsem dir> <gsem_run.py> <model> [<json out>]
exit 0 = every site sent reasoning_effort=medium in every case.
"""
import json, os, re, socket, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GSEM, GSEM_RUN, MODEL = sys.argv[1], sys.argv[2], sys.argv[3]
OUT = sys.argv[4] if len(sys.argv) > 4 else None
SEEN = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"effort": body.get("reasoning_effort", "<ABSENT>"),
                     "keys": sorted(k for k in body if k != "messages")})
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0,
                          "model": body.get("model", MODEL),
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant",
                                                   "content": '{"core_entities": []}'}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


s = socket.socket(); s.bind(("127.0.0.1", 0)); DP = s.getsockname()[1]; s.close()
srv = ThreadingHTTPServer(("127.0.0.1", DP), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{DP}/v1"

os.environ.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                  DEEPSEEK_API_KEY="dummy", DEEPSEEK_BASE_URL=BASE, DEEPSEEK_MODEL_NAME=MODEL,
                  GSEM_OMIT_TEMPERATURE="1", GSEM_TRAVERSAL_MAX_TOKENS="4096")
for v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(v, None)

SRC = open(GSEM_RUN, encoding="utf-8").read()
if not re.search(r"_effort\s*=\s*os\.environ\.get\(\"GSEM_REASONING_EFFORT\", \"medium\"\)\.strip\(\) or \"medium\"", SRC):
    print("FAIL: gsem_run.py does not resolve GSEM_REASONING_EFFORT with empty-means-medium"); sys.exit(4)
if not re.search(r"ChatOpenAI\([^)]*reasoning_effort=_effort", SRC, re.S):
    print("FAIL: gsem_run.py's answering ChatOpenAI does not pass reasoning_effort"); sys.exit(4)

sys.path.insert(0, GSEM)
sys.path.insert(0, os.path.join(GSEM, "src", "phase3", "retrieval"))
from langchain_openai import ChatOpenAI  # noqa: E402

rows, bad = [], []
for label, value in (("GSEM_REASONING_EFFORT=medium", "medium"), ("GSEM_REASONING_EFFORT= (empty)", "")):
    os.environ["GSEM_REASONING_EFFORT"] = value
    for m in ("agent", "find_start_two_stage"):
        sys.modules.pop(m, None)                     # both read the env var at import time

    import agent as traversal                        # site 1
    n = len(SEEN); traversal.call_llm([{"role": "user", "content": "ping"}])
    got = SEEN[n]["effort"] if len(SEEN) > n else "<NO REQUEST>"
    rows.append({"case": label, "site": "traversal agent.call_llm", "reasoning_effort": got})

    import find_start_two_stage as fst               # site 2
    n = len(SEEN); fst._EntityExtractor("dummy", BASE, MODEL).extract("chest pain")
    got = SEEN[n]["effort"] if len(SEEN) > n else "<NO REQUEST>"
    rows.append({"case": label, "site": "_EntityExtractor ChatOpenAI", "reasoning_effort": got})

    eff = os.environ.get("GSEM_REASONING_EFFORT", "medium").strip() or "medium"   # site 3, verbatim
    n = len(SEEN)
    ChatOpenAI(model=MODEL, openai_api_key="dummy", openai_api_base=BASE, reasoning_effort=eff).invoke("ping")
    got = SEEN[n]["effort"] if len(SEEN) > n else "<NO REQUEST>"
    rows.append({"case": label, "site": "answering ChatOpenAI", "reasoning_effort": got})

srv.shutdown()
for r in rows:
    print(f"  {r['case']:<32} {r['site']:<28} reasoning_effort={r['reasoning_effort']!r}")
    if r["reasoning_effort"] != "medium":
        bad.append(r)
print(f"  captured {len(SEEN)} requests, none of them billable (capture server on 127.0.0.1:{DP})")
if OUT:
    json.dump({"sites": rows, "captured": len(SEEN), "ok": not bad}, open(OUT, "w"), indent=1)
if bad:
    print("FAIL: reasoning_effort wrong or absent at " + "; ".join(f"{r['case']} {r['site']}" for r in bad)); sys.exit(4)
print("  OK: reasoning_effort=medium on the wire at all three sites, with the env var set AND empty")
