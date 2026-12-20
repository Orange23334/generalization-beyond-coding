#!/usr/bin/env python3
"""A scripted stand-in for the Anthropic Messages API, for FREE end-to-end tests of the Claude Code path.

No model is called and nothing leaves the machine: Claude Code is pointed at this server with
ANTHROPIC_BASE_URL (`run_stages.py --agent-base-url`) and a dummy key. It answers every POST
.../v1/messages with a short scripted agent episode, so a real Claude Code binary produces real
output files (stream-json, session transcripts, config dir) that every reader of
compare/coding_agents/claude_code can be tested on:

  turn 1 (request carries tools, no tool_result yet): a thinking block + one Bash tool_use that
         writes /workspace/answer.json (the command is MOCK_BASH_COMMAND, default below);
  turn 2 (the tool_result is back): a thinking block + the final text MOCK_FINAL_TEXT;
  any request without tools (Claude Code's own side calls, e.g. titles): a one-line text.

Every request is appended to --log as one JSON line (model, stream, tool names, output_config,
thinking, max_tokens, system size, first user text length and sha256, the sha256 of every user text
block, the kind of credential header, headers minus secrets), so a test can check what Claude Code
actually sent: the prompt (as one of the blocks), the model ids, effort, which tools were offered.
MOCK_DUMP_DIR=<dir> also writes every request body to <dir>/req_NNNN.json (debugging).

    python -m compare.coding_agents.claude_code.tools.mock_anthropic --port 18765 --log mock_requests.jsonl

Python 3.9 compatible, standard library only.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASH_COMMAND = os.environ.get(
    "MOCK_BASH_COMMAND",
    "printf '{\"answer\": \"42\"}' > /workspace/answer.json && cat /workspace/answer.json")
FINAL_TEXT = os.environ.get("MOCK_FINAL_TEXT", "Final answer: 42")
# MOCK_FIRST_TOOL=<tool name> (+ MOCK_FIRST_TOOL_INPUT=<JSON>): when the request offers that tool, the mock calls it
# first, then the Bash command, then gives the final text (for testing an MCP tool server). Claude Code 2.1.319
# offers MCP tools (and WebFetch) as deferred tools: only their names are listed, and the model loads a schema with
# ToolSearch ("select:<name>") before calling the tool. The mock does the same.
FIRST_TOOL = os.environ.get("MOCK_FIRST_TOOL", "")
FIRST_TOOL_INPUT = json.loads(os.environ.get("MOCK_FIRST_TOOL_INPUT") or "{}")
LOCK = threading.Lock()


def _text_of(content):
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text") or "")
    return "".join(out)


def _first_user_text(messages):
    for m in messages or []:
        if m.get("role") == "user":
            return _text_of(m.get("content"))
    return ""


def _user_block_hashes(messages):
    """sha256 of every text block of every user message. Claude Code 2.1.319 sends the prompt as its OWN text
    block, byte for byte, after a <system-reminder> block in the same user message (and a separate system-role
    context message), so the prompt is found among the blocks, never as the joined first message."""
    out = set()
    for m in messages or []:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        texts = [c] if isinstance(c, str) else [b.get("text") for b in c or []
                                                if isinstance(b, dict) and b.get("type") == "text"]
        for t in texts:
            if t:
                out.add(hashlib.sha256(t.encode("utf-8")).hexdigest())
    return sorted(out)


def _has_tool_result(messages):
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result"
                                       for b in c):
            return True
    return False


def _called(messages):
    """Names of the tools the assistant has called so far, in order."""
    return [b.get("name") for m in messages or [] if isinstance(m, dict) and m.get("role") == "assistant"
            for b in (m.get("content") if isinstance(m.get("content"), list) else [])
            if isinstance(b, dict) and b.get("type") == "tool_use"]


def _usage(req, out_tokens):
    n = max(1, len(json.dumps(req)) // 4)
    cw = n // 2
    return {"input_tokens": 3, "cache_creation_input_tokens": cw,
            "cache_read_input_tokens": n - cw - 3 if n - cw - 3 > 0 else 0,
            "cache_creation": {"ephemeral_5m_input_tokens": cw, "ephemeral_1h_input_tokens": 0},
            "output_tokens": out_tokens, "service_tier": "standard",
            "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}}


def _blocks(req):
    tools = req.get("tools") or []
    names = [t.get("name") for t in tools if isinstance(t, dict)]
    msgs = req.get("messages") or []
    sig = "mock-signature-" + uuid.uuid4().hex[:8]
    deferred = bool(FIRST_TOOL) and FIRST_TOOL not in names and "ToolSearch" in names and FIRST_TOOL in json.dumps(req)
    if FIRST_TOOL and (FIRST_TOOL in names or deferred):
        called = _called(msgs)
        if FIRST_TOOL not in called and FIRST_TOOL not in names and "ToolSearch" not in called:
            return [{"type": "thinking", "thinking": "", "signature": sig},
                    {"type": "tool_use", "id": "toolu_mock_" + uuid.uuid4().hex[:12], "name": "ToolSearch",
                     "input": {"query": "select:" + FIRST_TOOL, "max_results": 1}}], "tool_use"
        if FIRST_TOOL not in called:
            return [{"type": "thinking", "thinking": "", "signature": sig},
                    {"type": "tool_use", "id": "toolu_mock_" + uuid.uuid4().hex[:12], "name": FIRST_TOOL,
                     "input": FIRST_TOOL_INPUT}], "tool_use"
        if "Bash" not in called and "Bash" in names:
            return [{"type": "thinking", "thinking": "", "signature": sig},
                    {"type": "tool_use", "id": "toolu_mock_" + uuid.uuid4().hex[:12], "name": "Bash",
                     "input": {"command": BASH_COMMAND, "description": "Write the answer file"}}], "tool_use"
        return [{"type": "thinking", "thinking": "", "signature": sig},
                {"type": "text", "text": FINAL_TEXT}], "end_turn"
    if "Bash" in names and not _has_tool_result(msgs):
        return [{"type": "thinking", "thinking": "", "signature": sig},
                {"type": "tool_use", "id": "toolu_mock_" + uuid.uuid4().hex[:12], "name": "Bash",
                 "input": {"command": BASH_COMMAND, "description": "Write the answer file"}}], "tool_use"
    if names:
        return [{"type": "thinking", "thinking": "", "signature": sig},
                {"type": "text", "text": FINAL_TEXT}], "end_turn"
    return [{"type": "text", "text": "Mock title"}], "end_turn"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    log_path = None

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send_json(200, {"ok": True, "mock": True})

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("content-length", "0")
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            req = json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            req = {}
        path = self.path.split("?", 1)[0]
        if path.endswith("/count_tokens"):
            return self._send_json(200, {"input_tokens": max(1, len(raw) // 4)})
        if not path.endswith("/v1/messages"):
            return self._send_json(404, {"type": "error", "error": {"type": "not_found_error",
                                                                     "message": path}})
        blocks, stop = _blocks(req)
        model = req.get("model") or "mock"
        msg_id = "msg_mock_" + uuid.uuid4().hex[:16]
        out_tokens = 7 + sum(len(json.dumps(b)) // 8 for b in blocks)
        usage = _usage(req, out_tokens)
        fut = _first_user_text(req.get("messages"))
        rec = {"t": time.time(), "path": self.path, "model": model, "stream": bool(req.get("stream")),
               "tools": [t.get("name") for t in req.get("tools") or [] if isinstance(t, dict)],
               "output_config": req.get("output_config"), "thinking": req.get("thinking"),
               "max_tokens": req.get("max_tokens"), "n_messages": len(req.get("messages") or []),
               "system_chars": len(json.dumps(req.get("system") or "")),
               "first_user_len": len(fut.encode("utf-8")),
               "first_user_sha256": hashlib.sha256(fut.encode("utf-8")).hexdigest(),   # all blocks joined
               "user_text_block_sha256": _user_block_hashes(req.get("messages")),
               "headers": {k: v for k, v in self.headers.items()
                           if k.lower() not in ("x-api-key", "authorization")},
               "auth_kind": ("bearer" if (self.headers.get("authorization") or "").lower().startswith("bearer ")
                             else "x-api-key" if self.headers.get("x-api-key") else None),
               "reply_stop": stop, "reply_types": [b["type"] for b in blocks]}
        if self.log_path:
            with LOCK, open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if os.environ.get("MOCK_DUMP_DIR"):   # debugging: the whole request body, one file per call
            with LOCK:
                n = len(os.listdir(os.environ["MOCK_DUMP_DIR"]))
                with open(os.path.join(os.environ["MOCK_DUMP_DIR"], "req_%04d.json" % n), "wb") as f:
                    f.write(raw)
        message = {"id": msg_id, "type": "message", "role": "assistant", "model": model,
                   "content": blocks, "stop_reason": stop, "stop_sequence": None, "usage": usage}
        if not req.get("stream"):
            return self._send_json(200, message)

        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()

        def ev(name, data):
            self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()

        start_usage = dict(usage, output_tokens=1)
        ev("message_start", {"type": "message_start", "message": dict(
            message, content=[], stop_reason=None, usage=start_usage)})
        for i, b in enumerate(blocks):
            if b["type"] == "text":
                ev("content_block_start", {"type": "content_block_start", "index": i,
                                           "content_block": {"type": "text", "text": ""}})
                ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                           "delta": {"type": "text_delta", "text": b["text"]}})
            elif b["type"] == "thinking":
                ev("content_block_start", {"type": "content_block_start", "index": i,
                                           "content_block": {"type": "thinking", "thinking": "",
                                                             "signature": ""}})
                ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                           "delta": {"type": "signature_delta",
                                                     "signature": b["signature"]}})
            elif b["type"] == "tool_use":
                ev("content_block_start", {"type": "content_block_start", "index": i,
                                           "content_block": {"type": "tool_use", "id": b["id"],
                                                             "name": b["name"], "input": {}}})
                ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                           "delta": {"type": "input_json_delta",
                                                     "partial_json": json.dumps(b["input"])}})
            ev("content_block_stop", {"type": "content_block_stop", "index": i})
        ev("message_delta", {"type": "message_delta",
                             "delta": {"stop_reason": stop, "stop_sequence": None},
                             "usage": {"output_tokens": out_tokens}})
        ev("message_stop", {"type": "message_stop"})
        self.close_connection = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--log", default=None, help="append one JSON line per request")
    a = ap.parse_args()
    Handler.log_path = a.log
    srv = ThreadingHTTPServer((a.bind, a.port), Handler)
    print(f"mock anthropic listening on {a.bind}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
