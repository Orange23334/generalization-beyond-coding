"""Proof at no cost that reasoning_effort is on the wire from both of REMem's roles. No model endpoint is called.

    check_effort_on_wire.py <scratch dir> <out.json>        (run with the agent's Python, cwd = <scratch dir>)

A capture server on a loopback port stands in for the model endpoint. The two CacheOpenAI clients
are built as examples/tot_semantic.py builds them (extraction on the small model, question
answering on the backbone model) and infer() is called the way the three call sites call it. Every
request must carry reasoning_effort=medium and no temperature, with REMEM_REASONING_EFFORT set,
unset and empty.
"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
W, OUT = sys.argv[1], sys.argv[2]; SEEN = []
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "model": body.get("model"),
                     "effort": body.get("reasoning_effort", "<ABSENT>"),
                     "keys": sorted(k for k in body if k != "messages")})
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model"),
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": '{"temporal_facts": []}'}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
srv = HTTPServer(("127.0.0.1", 0), H); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{port}/v1"
from remem.llm import CacheOpenAI
rows, bad = [], []
for label, value in (("REMEM_REASONING_EFFORT=medium", "medium"), ("REMEM_REASONING_EFFORT unset", None),
                     ("REMEM_REASONING_EFFORT= (empty)", "")):
    if value is None: os.environ.pop("REMEM_REASONING_EFFORT", None)
    else: os.environ["REMEM_REASONING_EFFORT"] = value
    tag = label.replace(" ", "_").replace("=", "-")
    ext = CacheOpenAI(os.path.join(W, "extract_llm_cache", tag), llm_name=os.environ.get("SMALL_MODEL") or "gpt-5.6-luna", llm_base_url=BASE)
    qa = CacheOpenAI(os.path.join(W, "qa_llm_cache", tag), llm_name=os.environ.get("BACKBONE_MODEL") or "gpt-5.6-sol", llm_base_url=BASE)
    n = len(SEEN)   # extraction role, the call exactly as temporal_extraction_openai.py:40 makes it
    ext.infer(messages=[{"role": "user", "content": "ping"}], response_format={"type": "json_object"}, seed=0, temperature=0.0)
    rows.append({"case": label, "role": "extraction temporal_extraction_openai.py:40", "seen": SEEN[n] if len(SEEN) > n else "<NO REQUEST>"})
    n = len(SEEN)   # QA role, as agent/answer_generator.py:447
    qa.infer([{"role": "system", "content": "s"}, {"role": "user", "content": "ping"}])
    rows.append({"case": label, "role": "QA answer_generator.py:447", "seen": SEEN[n] if len(SEEN) > n else "<NO REQUEST>"})
    n = len(SEEN)   # QA role, as agent/tools/tool_selector.py:255
    qa.infer([{"role": "developer", "content": "d"}, {"role": "user", "content": "ping2"}], response_format={"type": "json_object"})
    rows.append({"case": label, "role": "QA tool_selector.py:255", "seen": SEEN[n] if len(SEEN) > n else "<NO REQUEST>"})
srv.shutdown()
for r in rows:
    s = r["seen"]; eff = s["effort"] if isinstance(s, dict) else s
    print(f"  {r['case']:<32} {r['role']:<50} reasoning_effort={eff!r}  keys={s['keys'] if isinstance(s, dict) else '-'}")
    if not isinstance(s, dict) or s["effort"] != "medium" or "temperature" in s["keys"]:
        bad.append(r)
print(f"  captured {len(SEEN)} requests on 127.0.0.1:{port}, none billable")
json.dump({"what": "reasoning_effort seen in the request body by a loopback capture server, both roles, env set/unset/empty",
           "sites": rows, "captured": len(SEEN), "ok": not bad}, open(OUT, "w"), indent=1)
if bad:
    print("FAIL: reasoning_effort wrong or absent, or temperature present, at " + "; ".join(f"{r['case']} {r['role']}" for r in bad)); sys.exit(4)
print("  OK: reasoning_effort=medium on the wire from both roles, temperature dropped, with the variable set, unset AND empty")
