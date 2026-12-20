#!/usr/bin/env python3
"""Relay the CRAG mock API (a server published on the host's loopback only) to Harbor trial containers.

    python benchmarks/crag/tools/crag_api_relay.py --port 52820 --bind 172.17.0.1 --log DIR/crag_api_calls.jsonl

WHY A RELAY. A Harbor trial container cannot reach the host's loopback, and the mock-API container
stays bound to 127.0.0.1 (it needs no exposure beyond the host). A host process bound on the Docker
bridge address is reachable from inside a trial's network, so this relay listens there and forwards
to the server. Pass the bridge address with --bind (repeatable; without --bind the relay listens on
127.0.0.1 only); --upstream-host and --upstream-port name the server (default 127.0.0.1:8000).

WHAT IT DOES. Forwards, unchanged, POSTs to the official server's endpoint paths (/open/, /movie/, /finance/, /music/,
/sports/) and GETs of /, /openapi.json and /docs. Request and response bodies are not altered or
capped. A leading /i/<task-id> path segment (set in each task's CRAG_SERVER by make_mockapi_tasks.py)
is stripped and logged, so calls are attributed per trial while the benchmark's client (pycragapi.py)
stays byte-identical.

SAFETY. Fixed upstream; no other path is forwarded. Answers only loopback and 172.16.0.0/12 clients (Harbor puts each
trial on its own compose network inside that range). Read-only service; no credentials pass through it.
Log line: ts, client, item, method, path, status, req_bytes, resp_bytes, latency_s, body (first 300 chars).
"""
import argparse, http.client, ipaddress, json, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALLOWED = [ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("172.16.0.0/12")]
POST_PREFIXES = ("/open/", "/movie/", "/finance/", "/music/", "/sports/")
GET_PATHS = ("/", "/openapi.json", "/docs")
ITEM_RE = re.compile(r"^/i/([A-Za-z0-9_.-]{1,64})(/.*)?$")


def split_item(raw_path):
    """'/i/crag-00088/finance/get_eps' -> ('crag-00088', '/finance/get_eps'); no prefix -> ('', path)."""
    path = raw_path.split("?", 1)[0]
    m = ITEM_RE.match(path)
    if m:
        return m.group(1), (m.group(2) or "/")
    return "", path


def forwardable(method, path):
    if method == "POST":
        return path.startswith(POST_PREFIXES) and ".." not in path
    if method == "GET":
        return path in GET_PATHS
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--bind", action="append", default=[])
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=8000)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    binds = a.bind or ["127.0.0.1"]
    log_lock = threading.Lock()

    def log(rec):
        with log_lock, open(a.log, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _refuse(self, code, msg):
            self.close_connection = True  # an unread request body must not bleed into the next request
            b = json.dumps({"error": msg}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _handle(self, method):
            t0 = time.time()
            client = self.client_address[0]
            if not any(ipaddress.ip_address(client) in n for n in ALLOWED):
                return self._refuse(403, "client not allowed")
            item, path = split_item(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n > 0 else b""
            rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t0)), "client": client, "item": item,
                   "method": method, "path": path, "req_bytes": len(body),
                   "body": body[:300].decode("utf-8", "replace")}
            if not forwardable(method, path):
                rec.update(status=404, resp_bytes=0, latency_s=round(time.time() - t0, 3), refused=True)
                log(rec)
                return self._refuse(404, "not a CRAG mock API path")
            try:
                c = http.client.HTTPConnection(a.upstream_host, a.upstream_port, timeout=a.timeout)
                hdrs = {"Content-Type": self.headers.get("Content-Type", "application/json"),
                        "Accept": self.headers.get("Accept", "application/json")}
                c.request(method, path, body=body if method == "POST" else None, headers=hdrs)
                r = c.getresponse()
                data = r.read()
                status, ctype = r.status, r.getheader("Content-Type", "application/json")
                c.close()
            except Exception as e:
                rec.update(status=504, resp_bytes=0, latency_s=round(time.time() - t0, 3),
                           error=f"{type(e).__name__}: {e}"[:300])
                log(rec)
                return self._refuse(504, "the CRAG mock API did not answer")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            rec.update(status=status, resp_bytes=len(data), latency_s=round(time.time() - t0, 3))
            log(rec)

        def do_POST(self):
            self._handle("POST")

        def do_GET(self):
            self._handle("GET")

    servers = []
    for b in binds:
        s = ThreadingHTTPServer((b, a.port), H)
        s.daemon_threads = True
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
    print(f"crag relay on {', '.join(f'{b}:{a.port}' for b in binds)} -> "
          f"http://{a.upstream_host}:{a.upstream_port}  log {a.log}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
