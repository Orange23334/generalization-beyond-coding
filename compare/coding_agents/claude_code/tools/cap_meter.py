#!/usr/bin/env python3
"""A metering proxy with a HARD dollar cap, for paid tests of the Claude Code path through an Anthropic-format endpoint.

Claude Code in the container talks to http://$DOCKER_BRIDGE_IP:<port>/<path of the endpoint> with a dummy key
(`run_stages.py --agent-base-url ... --extra-allow-host $DOCKER_BRIDGE_IP`). This proxy forwards each Messages API
call to the upstream endpoint with ITS OWN bearer token (taken from the environment of this process, never from the
container, so no trace can contain it), streams the answer back unchanged, and writes one JSON line per call: time,
model asked and served, effort asked (output_config.effort), usage (message_start + message_delta), cost at
Anthropic list prices times --price-scale.

THE CAP IS HARD: before a call is forwarded it reserves a worst-case cost (prompt bytes / 3.5 tokens at the 1-hour
cache-write rate, plus 32k output tokens), and the call is refused with an HTTP 400 invalid_request_error if spent +
open reservations + this reservation would pass --cap. Claude Code does not retry a 400, so the trial ends at once.
When a call finishes, its reservation is replaced by its real cost. Spending can therefore not pass the cap unless a
single call outputs more than 32k tokens (a medium-effort turn does not come near that; the log shows the largest).

    CAP_METER_UPSTREAM_KEY=... python -m compare.coding_agents.claude_code.tools.cap_meter \
        --upstream https://<endpoint host> --port 52931 --cap 10 \
        --log usage.jsonl [--price-scale 1.0] [--bind $DOCKER_BRIDGE_IP --bind 127.0.0.1]
    python -m compare.coding_agents.claude_code.tools.cap_meter --summary usage.jsonl

The upstream must accept `Authorization: Bearer <key>` (an Anthropic-format gateway).
Python 3.8+, standard library only (prices from cost.py).
"""
import argparse
import http.client
import ipaddress
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..")))
from compare.coding_agents.claude_code import cost as cc  # noqa: E402

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "host", "x-api-key", "authorization", "accept-encoding"}
LOCK = threading.Lock()
STATE = {"spent": 0.0, "reserved": 0.0, "calls": 0, "refused": 0}


def worst_case(nbytes, model, scale):
    try:
        r = cc._rates(cc.canonical(model), nbytes / 3.5)
    except cc.UnknownModel:
        r = cc._rates("claude-opus-5-5", nbytes / 3.5)
    return ((nbytes / 3.5) * r["cw1h"] + 32000 * r["output"]) * 1e-6 * scale


def cost_of(usage, model, scale):
    tok = cc._from_usage(usage)
    prompt = tok["input"] + tok["cache_read"] + tok["cw5m"] + tok["cw1h"]
    lst, _ = cc._price(tok, cc._rates(cc.canonical(model), prompt))
    return lst * scale


def merge(dst, u):
    for k, v in (u or {}).items():
        if isinstance(v, dict):
            dst[k] = merge(dict(dst.get(k) or {}), v)
        elif v or k not in dst:
            dst[k] = v
    return dst


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    cfg = None

    def log_message(self, fmt, *args):
        pass

    def _admitted(self):
        ip = ipaddress.ip_address(self.client_address[0])
        return ip.is_loopback or any(ip in n for n in self.cfg["cidrs"])

    def _error(self, code, msg):
        body = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": msg}}).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._error(404, "cap_meter forwards POST /v1/messages only")

    def do_POST(self):
        c = self.cfg
        if not self._admitted():
            return self._error(403, "client not admitted")
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        try:
            req = json.loads(body.decode("utf-8") or "{}")
        except ValueError:
            req = {}
        model = req.get("model") or "?"
        reserve = worst_case(len(body), model, c["scale"])
        with LOCK:
            if STATE["spent"] + STATE["reserved"] + reserve > c["cap"]:
                STATE["refused"] += 1
                refused = True
            else:
                STATE["reserved"] += reserve
                STATE["calls"] += 1
                refused = False
        rec = {"t": time.time(), "path": self.path.split("?")[0], "model": model,
               "effort": (req.get("output_config") or {}).get("effort"), "stream": bool(req.get("stream")),
               "req_bytes": len(body), "reserve_usd": round(reserve, 6)}
        if refused:
            rec["refused"] = "cap"
            self._log(rec)
            return self._error(400, "local spend cap of %.2f USD reached (cap_meter)" % c["cap"])
        usage, status, served = {}, None, None
        try:
            conn = (http.client.HTTPConnection(c["host"], c["port"], timeout=c["timeout"]) if c["plain"]
                    else http.client.HTTPSConnection(c["host"], c["port"] or 443, timeout=c["timeout"]))
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            hdr.update({"Host": c["host"], "Authorization": "Bearer " + c["token"],
                        "Content-Length": str(len(body)), "Accept-Encoding": "identity"})
            conn.request("POST", self.path, body=body, headers=hdr)
            resp = conn.getresponse()
            status = resp.status
            self.send_response(status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            pending = b""
            whole = []
            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
                whole.append(chunk)
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if line.startswith(b"data:"):
                        try:
                            ev = json.loads(line[5:].strip() or b"{}")
                        except ValueError:
                            continue
                        if ev.get("type") == "message_start":
                            served = (ev.get("message") or {}).get("model")
                            merge(usage, (ev.get("message") or {}).get("usage"))
                        elif ev.get("type") == "message_delta":
                            merge(usage, ev.get("usage"))
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            if not usage:
                try:
                    o = json.loads(b"".join(whole).decode("utf-8"))
                    served = o.get("model")
                    merge(usage, o.get("usage"))
                except ValueError:
                    pass
        except Exception as e:  # upstream or client failure: the call is recorded, the reservation released
            rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        finally:
            cost = cost_of(usage, model, c["scale"]) if usage else 0.0
            with LOCK:
                STATE["reserved"] -= reserve
                STATE["spent"] += cost
                spent = STATE["spent"]
            rec.update({"status": status, "served_model": served, "usage": usage, "cost_usd": round(cost, 6),
                        "spent_usd": round(spent, 6)})
            self._log(rec)

    def _log(self, rec):
        with LOCK, open(self.cfg["log"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        with open(self.cfg["log"] + ".spent", "w") as fh:
            fh.write("%.6f\n" % STATE["spent"])


def summary(path):
    n = refused = 0
    tot = 0.0
    by = {}
    eff = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("refused"):
            refused += 1
            continue
        n += 1
        tot += r.get("cost_usd") or 0
        k = (r.get("model"), r.get("served_model"))
        by[k] = by.get(k, 0) + 1
        eff[r.get("effort")] = eff.get(r.get("effort"), 0) + 1
    print("calls %d (refused at the cap: %d), cost %.4f USD at the configured prices" % (n, refused, tot))
    for (m, s), k in sorted(by.items(), key=lambda x: -x[1]):
        print("  asked %s, served %s: %d call(s)" % (m, s, k))
    print("  effort asked: %s" % eff)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream")
    ap.add_argument("--port", type=int, default=52931)
    ap.add_argument("--bind", action="append", default=None)
    ap.add_argument("--client-cidr", action="append", default=["172.16.0.0/12", "192.168.0.0/16"])
    ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--price-scale", type=float, default=1.0,
                    help="multiply Anthropic list prices by this (use the endpoint's own price if higher)")
    ap.add_argument("--log", default="cap_meter_usage.jsonl")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--summary")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    token = os.environ.get("CAP_METER_UPSTREAM_KEY")
    if not token or not a.upstream:
        sys.exit("need --upstream and CAP_METER_UPSTREAM_KEY in the environment")
    if os.path.exists(a.log + ".spent"):
        STATE["spent"] = float(open(a.log + ".spent").read().strip() or 0)   # a restart keeps counting
    up = urlparse(a.upstream)
    Handler.cfg = {"host": up.hostname, "port": up.port, "plain": up.scheme == "http", "token": token, "cap": a.cap, "scale": a.price_scale,
                   "log": a.log, "timeout": a.timeout, "cidrs": [ipaddress.ip_network(c) for c in a.client_cidr]}
    servers = []
    for b in (a.bind or ["127.0.0.1"]):
        s = ThreadingHTTPServer((b, a.port), Handler)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
    print("cap_meter on %s:%d -> %s, cap %.2f USD (spent so far %.4f), price scale %.3f, admits %s" % (
        ",".join(a.bind or ["127.0.0.1"]), a.port, Handler.cfg["host"], a.cap, STATE["spent"], a.price_scale,
        a.client_cidr), flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
