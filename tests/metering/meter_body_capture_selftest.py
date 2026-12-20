"""Offline end-to-end test of the usage meter's body capture. No model endpoint, no spend.

Starts a fake upstream that answers both API shapes:
  /v1/chat/completions  -> non-streaming JSON with a tool call
  /v1/responses         -> SSE stream with a reasoning item + output_text + usage
then runs usage_meter in front of it with METER_BODY_DIR set, makes one call of each shape plus one
upstream failure, and asserts that the captured bodies.jsonl carries what a trace reader needs: the
prompt, the model's visible text, the tool call with its arguments, and the error path. It then checks
that capture is on by default, can be switched off, and stops at its disk and size guards.

    python3 tests/metering/meter_body_capture_selftest.py     # MBT_OUT=<dir> keeps the output there

The default-on check needs METER_BODY_MIN_FREE_GB (15) of free space on the output filesystem.
"""
import json, os, subprocess, sys, tempfile, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

METER = os.environ.get("METER_PY") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "compare", "metering", "usage_meter.py")
# A key-shaped string built at run time; the test asserts that it never reaches a log.
FAKE_KEY = "sk-" + "x" * 24
# A stand-in for an encrypted reasoning item, which the capture must keep as it came.
FAKE_BLOB = "enc-" + "fake" * 3
OUT = os.environ.get("MBT_OUT") or tempfile.mkdtemp(prefix="meter_body_test_")
os.makedirs(OUT, exist_ok=True)
for f in ("bodies.jsonl", "usage.jsonl", "usage2.jsonl"):
    p = os.path.join(OUT, f)
    if os.path.exists(p):
        os.remove(p)

NONSTREAM = {
    "id": "chatcmpl-test", "model": "gpt-5.6-sol",
    "choices": [{"index": 0, "message": {
        "role": "assistant",
        "content": "Thought: the radius ratio puts K+ in eightfold coordination.",
        "tool_calls": [{"id": "call_abc", "type": "function", "function": {
            "name": "query_gwas_catalog",
            "arguments": '{"variants": ["rs2366858", "rs1471633"]}'}}]}}],
    "usage": {"prompt_tokens": 750, "completion_tokens": 42, "total_tokens": 792,
              "completion_tokens_details": {"reasoning_tokens": 19}},
}
SSE_FRAMES = [
    {"type": "response.output_item.added",
     "item": {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": FAKE_BLOB}},
    {"type": "response.output_text.delta", "delta": "The answer is "},
    {"type": "response.output_text.delta", "delta": "eightfold coordination."},
    {"type": "response.completed", "response": {"model": "gpt-5.6-sol", "usage": {
        "input_tokens": 837, "output_tokens": 35, "total_tokens": 872,
        "output_tokens_details": {"reasoning_tokens": 19},
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}}}},
]


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if self.path.endswith("/responses"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("x-request-id", "req-stream-1")
            self.end_headers()
            for fr in SSE_FRAMES:
                self.wfile.write(b"data: " + json.dumps(fr).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            data = json.dumps(NONSTREAM).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("x-request-id", "req-nonstream-1")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


def free_port():
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); n = s.getsockname()[1]; s.close(); return n


srv = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
up_port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

env = dict(os.environ, METER_BODY_DIR=OUT, METER_429_RETRIES="0")
port = free_port()
meter = subprocess.Popen(
    [sys.executable, METER, "--upstream", f"http://127.0.0.1:{up_port}", "--port", str(port),
     "--log", os.path.join(OUT, "usage.jsonl"), "--label", "selftest/bodies"],
    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

def wait_up(p, proc, secs=25):
    import socket
    t = time.time()
    while time.time() - t < secs:
        if proc.poll() is not None:
            return False
        try:
            s = socket.create_connection(("127.0.0.1", p), 0.5); s.close(); return True
        except OSError:
            time.sleep(0.2)
    return False


if not wait_up(port, meter):
    print("FAILED: meter did not come up"); print(meter.stdout.read()[:2000]); meter.kill(); sys.exit(1)
print(f"  meter on {port}, upstream on {up_port}")


def call(path, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + FAKE_KEY,
                                          "X-Meter-Item": "item-42"})
    try:
        return urllib.request.urlopen(req, timeout=12).read()
    except urllib.error.HTTPError as e:
        return e.read()
    except Exception as e:
        print(f"     (call raised {type(e).__name__}: {e})"); return b""


print("  -> call 1 (non-stream)"); call("/v1/chat/completions",
     {"model": "gpt-5.6-sol", "reasoning_effort": "medium",
      "messages": [{"role": "user", "content": "Which coordination number applies to KCl?"}],
      "tools": [{"type": "function", "function": {"name": "query_gwas_catalog"}}]})
print("  -> call 2 (stream)"); call("/v1/responses",
     {"model": "gpt-5.6-sol", "stream": True, "reasoning": {"effort": "medium"},
      "input": [{"role": "user", "content": "Explain the radius ratio rule."}]})
time.sleep(1.0)
meter.terminate()
try:
    meter.wait(timeout=10)
except subprocess.TimeoutExpired:
    meter.kill()
srv.shutdown()

# UPSTREAM-FAILURE PATH: a meter whose upstream port has no listener at all -> ECONNREFUSED -> 502.
print("  -> call 3 (upstream refuses)")
dead = free_port()
port3 = free_port()
m3 = subprocess.Popen([sys.executable, METER, "--upstream", f"http://127.0.0.1:{dead}",
                       "--port", str(port3), "--log", os.path.join(OUT, "usage.jsonl"),
                       "--label", "selftest/bodies"],
                      env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if wait_up(port3, m3):
    r3 = urllib.request.Request(f"http://127.0.0.1:{port3}/v1/chat/completions",
                                data=json.dumps({"model": "gpt-5.6-sol",
                                                 "messages": [{"role": "user", "content": "dead upstream"}]}).encode(),
                                headers={"Content-Type": "application/json", "X-Meter-Item": "item-42"})
    try: urllib.request.urlopen(r3, timeout=15).read()
    except urllib.error.HTTPError as e: e.read()
    except Exception as e: print(f"     (call 3 raised {type(e).__name__})")
    time.sleep(0.8)
m3.terminate()
try: m3.wait(timeout=10)
except subprocess.TimeoutExpired: m3.kill()

print("\n=== bodies.jsonl ===")
rows = [json.loads(l) for l in open(os.path.join(OUT, "bodies.jsonl"), encoding="utf-8") if l.strip()]
print(f"  {len(rows)} records")
ok = True


def check(name, cond, detail=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    ok = ok and cond


blob = json.dumps(rows, ensure_ascii=False)
check("3 records (non-stream, stream, upstream failure)", len(rows) == 3, f"got {len(rows)}")
ns = next((r for r in rows if r.get("request_id") == "req-nonstream-1"), None)
st = next((r for r in rows if r.get("request_id") == "req-stream-1"), None)
er = next((r for r in rows if r.get("status") == 502), None)

check("non-stream: prompt captured", bool(ns) and "Which coordination number applies to KCl?" in json.dumps(ns["request"]))
check("non-stream: visible model text captured",
      bool(ns) and "eightfold coordination" in json.dumps(ns["response"]))
check("non-stream: TOOL CALL + arguments captured",
      bool(ns) and "query_gwas_catalog" in json.dumps(ns["response"]) and "rs2366858" in json.dumps(ns["response"]))
check("stream: every SSE frame kept in order",
      bool(st) and isinstance(st.get("response_frames"), list) and len(st["response_frames"]) == 4,
      f"got {len(st.get('response_frames') or []) if st else 'none'}")
check("stream: output_text deltas reassemble",
      bool(st) and "".join(f.get("delta", "") for f in st["response_frames"]) == "The answer is eightfold coordination.")
check("stream: encrypted reasoning item preserved as-is",
      bool(st) and FAKE_BLOB in json.dumps(st["response_frames"]))
check("error path: the failed request is still recorded", bool(er) and "messages" in json.dumps(er.get("request")))
check("item marker joins to usage.jsonl", all(r.get("item") == "item-42" for r in rows))
check("KEY NEVER LOGGED (no headers, no token)", FAKE_KEY not in blob)

u = [json.loads(l) for l in open(os.path.join(OUT, "usage.jsonl"), encoding="utf-8") if l.strip()]
check("usage.jsonl unchanged in shape and joinable", len(u) == 3 and all("request_id" in x for x in u))
check("token accounting still correct",
      any((x.get("usage") or {}).get("completion_tokens") == 42 for x in u)
      and any((x.get("usage") or {}).get("output_tokens") == 35 for x in u))

print("\n=== default-on, explicit off, and the disk guard ===")

def run_meter(extra_env, logname, bodies_dir_expected, big=False):
    """Start a meter with extra_env, make one call, return the path it should have captured into."""
    e = dict(os.environ); e.pop("METER_BODY_DIR", None); e.update(extra_env)
    s2 = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    up = s2.server_address[1]
    threading.Thread(target=s2.serve_forever, daemon=True).start()
    pt = free_port()
    m = subprocess.Popen([sys.executable, METER, "--upstream", f"http://127.0.0.1:{up}",
                          "--port", str(pt), "--log", os.path.join(OUT, logname),
                          "--label", "selftest/modes"],
                         env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if wait_up(pt, m):
        r = urllib.request.Request(f"http://127.0.0.1:{pt}/v1/chat/completions",
                                   data=json.dumps({"model": "m", "messages": [
                                       {"role": "user",
                                        "content": ("guard probe " + "x" * 4000) if big else "guard probe"}]}).encode(),
                                   headers={"Content-Type": "application/json"})
        try: urllib.request.urlopen(r, timeout=20).read()
        except Exception: pass
        time.sleep(0.8)
    m.terminate()
    try: out_txt = m.communicate(timeout=10)[0]
    except subprocess.TimeoutExpired: m.kill(); out_txt = ""
    s2.shutdown()
    return out_txt

# 1. DEFAULT ON -- no METER_BODY_DIR at all; capture must land beside the --log file.
sub = os.path.join(OUT, "defaulton"); os.makedirs(sub, exist_ok=True)
run_meter({}, "defaulton/usage.jsonl", None)
dflt = os.path.join(sub, "bodies.jsonl")
check("DEFAULT ON: bodies.jsonl appears beside usage.jsonl with no env var set", os.path.exists(dflt))
if os.path.exists(dflt):
    r0 = json.loads(open(dflt, encoding="utf-8").readline())
    check("DEFAULT ON: that record carries the prompt", "guard probe" in json.dumps(r0["request"]))

# 2. EXPLICIT OFF
sub2 = os.path.join(OUT, "explicitoff"); os.makedirs(sub2, exist_ok=True)
run_meter({"METER_BODY_DIR": "off"}, "explicitoff/usage.jsonl", None)
check("METER_BODY_DIR=off writes no bodies.jsonl",
      not os.path.exists(os.path.join(sub2, "bodies.jsonl")))
check("METER_BODY_DIR=off still writes usage.jsonl",
      os.path.getsize(os.path.join(sub2, "usage.jsonl")) > 0)

# 3. FREE-SPACE GUARD -- an absurd floor must stop capture on the very first check and say so.
sub3 = os.path.join(OUT, "guarded"); os.makedirs(sub3, exist_ok=True)
txt = run_meter({"METER_BODY_MIN_FREE_GB": "999999"}, "guarded/usage.jsonl", None)
g = os.path.join(sub3, "bodies.jsonl")
stopped = False
if os.path.exists(g):
    for l in open(g, encoding="utf-8"):
        if "_meter_body_capture_stopped" in l: stopped = True
check("FREE-SPACE GUARD fires and leaves a visible marker instead of a body", stopped)
check("FREE-SPACE GUARD says so on the meter's stdout", "body capture STOPPED" in (txt or ""))
check("FREE-SPACE GUARD does not stop the call being metered",
      os.path.getsize(os.path.join(sub3, "usage.jsonl")) > 0)

# 4. PER-PAYLOAD CAP -- 1 KB cap must replace the payload with a visible marker, not drop the record.
sub4 = os.path.join(OUT, "capped"); os.makedirs(sub4, exist_ok=True)
run_meter({"METER_BODY_MAX_KB": "1"}, "capped/usage.jsonl", None, big=True)
c = os.path.join(sub4, "bodies.jsonl")
marked = False
if os.path.exists(c):
    r4 = json.loads(open(c, encoding="utf-8").readline())
    marked = isinstance(r4.get("request"), dict) and "_truncated_by_meter" in r4["request"]
    check("PER-PAYLOAD CAP still records the row (join key intact)", bool(r4.get("request_id")))
check("PER-PAYLOAD CAP replaces the oversize payload with a visible marker", marked)

print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
