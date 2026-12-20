#!/usr/bin/env python3
"""Meter every model call an agent makes: tokens, latency, model, status, in one format.

    python usage_meter.py --upstream https://<endpoint-host> --port 8890 --log <run>/usage.jsonl [--label smoke]
    export OPENAI_BASE_URL=http://127.0.0.1:8890<path of the endpoint URL, if it has one>

WHY. Purpose-built agents account for tokens each in their own way (a CSV of costs, prompt logs, a
usage field, a counter that reads zero after a change of API route), and many record elapsed time
only. The egress proxy sees CONNECT tunnels, not usage. This program sits in front of the model
endpoint as plain HTTP, forwards every request unchanged, and writes one JSONL record per call in
the shape cost_gate.py reads (`usage.prompt_tokens/completion_tokens` for chat and embeddings,
`usage.input_tokens/output_tokens` for /responses), so one meter and one cost projection serve
every agent.

WHAT IT DOES TO THE REQUEST. Nothing, except: `Accept-Encoding` is dropped so the upstream answers
uncompressed (the body has to be read for usage), and a streaming chat completion gets
`stream_options.include_usage: true` when the caller did not set it, which makes the endpoint
append the usage chunk it otherwise omits. Streamed responses are relayed chunk by chunk as they
arrive; the record is written when the stream ends.

NETWORK. The meter honours HTTPS_PROXY for its own upstream connection (CONNECT tunnel), so a run
behind egress_proxy.py still shows the endpoint in the egress log: set NO_PROXY=127.0.0.1 for the
agent (it talks to the meter in the clear) and HTTPS_PROXY for the meter.

WHO MAY USE IT (--client-cidr, see _admits/_forward). A non-loopback --bind makes the meter reachable
by every container on the host, so the admitted set is explicit. It is: loopback, plus every
--client-cidr, plus the meter's OWN bind addresses and (unless --no-host-addrs) the host's own
addresses. The last two matter because a refusal here is otherwise indistinguishable from a refusal
by the endpoint: a host-side client that dials the meter on the Docker bridge address is SNATed by
the Docker hairpin to another address of the host, which no bridge CIDR contains. Every refusal is
WRITTEN to the log (status 403, meter_refused true, refuse_reason), so a policy refusal is auditable
instead of silent, and every record carries `client`, the source address the meter saw AFTER any
NAT. The refusal itself stays: other users of the host must not reach the meter.

PRICING IS TWO CONVENTIONS, BOTH REPORTED (summary()). `cost_usd` bills every input token at the
full input rate. `cost_usd_cached_input_at_tenth` bills CACHED input at a tenth of the input rate
(--cached-input-factor), the rule the coding-agent side of the comparison is priced by. The gap is
not small where most input tokens are cache reads, so --summary reports BOTH, named, with the
cached-token counts and the cache share, and any table cell can say which rule it used. Per-model
prices are the table GATEWAY_PRICES_PER_1M below; --prices <file> (or METER_PRICES) loads a JSON
file shaped like prices.example.json over it.

RATE LIMITS. An upstream 429 is waited out and the identical request re-sent: Retry-After when the
endpoint sends it, else METER_429_BASE_WAIT (15 s) x attempt (cap 120 s), up to METER_429_RETRIES
times (default 8; 0 disables). The record carries retries_429 and wait_429_s, and --summary totals
them, so a run's timing can be read net of a rate limiter shared with other users.

ENDPOINT-SPECIFIC SWITCHES. All are inert unless set:
  METER_STRIP_KEYS          comma list of top-level request keys to drop (logged as stripped_keys),
                            for an endpoint that rejects a parameter a client always sends
  METER_MODEL_PREFIXES      comma list of provider prefixes removed from a model id before the price
                            lookup (a route name in front of the model name)
  METER_REQUEST_ID_HEADERS  comma list of response headers tried for the request id after x-request-id
  METER_ANTHROPIC_BEARER=1  on a path containing /anthropic/, send the x-api-key value as a Bearer token
  METER_CLAUDE_CACHE=auto   add prompt-caching markers to Claude requests that carry none
  METER_CLAUDE_FLATTEN      join list-shaped Claude replies on the chat route into one string

DENOMINATORS. A run that RESUMES may pay for only some of its items (7 new ones out of 10, say), and
cost/k is then wrong by k/paid. The log cannot know this, so --paid-items N is passed in and
cost_usd_per_paid_item is reported from it; --group-by label|item|model|effort|... splits calls, tokens
and both costs by any marker the records already carry. METER_ITEM_FILE (a path the driver rewrites
with the id it is working on) or an X-Meter-Item request header puts a per-item marker ON the records.

Summarise a log:  python usage_meter.py --summary <run>/usage.jsonl [--in-price 10 --out-price 60]
                  [--paid-items 7] [--group-by label] [--prices prices.json]
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
              "transfer-encoding", "upgrade", "host", "accept-encoding", "content-length"}
# Read by the meter, never forwarded: the caller's per-item marker (see DENOMINATORS in the docstring).
METER_ONLY_REQUEST_HEADERS = {"x-meter-item"}


def _item_from_file():
    """METER_ITEM_FILE's current contents, or None. Re-read per request: the point is that it CHANGES."""
    p = os.environ.get("METER_ITEM_FILE")
    if not p:
        return None
    try:
        v = open(p, encoding="utf-8", errors="replace").read().strip()
    except OSError:
        return None
    return v[:200] or None


# FULL-TRACE CAPTURE, on by default. It changes NOTHING an agent sends or receives: the request is
# forwarded byte-identical and the response relayed unchanged; this only keeps a copy of what already
# passed through. Unlike METER_ITEM_FILE / METER_STRIP_KEYS it is on without being asked, because a
# trace nobody remembered to switch on is the failure it exists to prevent.
#
# WHY IT EXISTS. Several published agents discard part of their own output in process (a reply
# appended to a local list that is never written, a node whose output no writer persists, a response
# variable rebound on a retry path), and a client whose read timeout fires never receives a reply
# that the endpoint still served and billed. No artifact of such a run holds those turns, but this
# process sees every one of them: the request body is already parsed below to strip keys and inject
# stream usage, and the response is already parsed to read usage, non-streaming body and every SSE
# frame alike. Keeping them costs one append per call. The meter drains upstream to completion even
# when the client is gone (see the streaming branch), so its view is the only complete one.
#
# WHERE IT WRITES. Unset, capture lands in the directory of --log, i.e. bodies.jsonl beside that
# run's usage.jsonl, so every run gets it with no extra setting. METER_BODY_DIR=<path> redirects it
# and METER_BODY_DIR=off|0|none disables it.
#
# WHAT IT WRITES. One JSON object per call, appended to <capture dir>/bodies.jsonl, joinable to
# usage.jsonl on request_id (and on ts+label+item where the endpoint returned no request id):
#   {ts, label, item, path, model, stream, status, request_id, client_gone, request,
#    response, response_frames}
# `request` is the agent's ORIGINAL body, before stream_options injection or METER_STRIP_KEYS: what
# the published system actually sent. `response` is the parsed non-streaming body; for a stream,
# `response_frames` is the ordered list of decoded SSE `data:` objects, which on /responses is the
# full item sequence (reasoning items, output_text deltas, tool calls) and on /chat/completions the
# full delta sequence. Together these answer, per call: what the task was, what the model said,
# which tool it called with which arguments, and what came back.
#
# WHAT IT DOES NOT WRITE: headers. The API key lives in a header and never enters this file.
# Message text does, which is the whole point, so bodies.jsonl is run data: it holds benchmark
# questions and model answers and is handled like the rest of a run folder.
#
# THREE GUARDS, so that capture cannot fill a disk shared with other work. In order of which fires
# first:
#   METER_BODY_MIN_FREE_GB (default 15) -- checked every 100 captures via statvfs on the target dir.
#       Below it, capture stops for the life of the process.
#   METER_BODY_BUDGET_MB   (default 3072) -- per-meter-process ceiling on bytes written.
#   METER_BODY_MAX_KB      (default 512) -- per-payload ceiling; a bigger payload is replaced by
#       {"_truncated_by_meter": <bytes>} so the record still joins and the omission is visible.
# When a guard fires, ONE marker line {"_meter_body_capture_stopped": reason, ...} is appended to
# bodies.jsonl and one line goes to the meter's stdout. Capture never fails a call either way.
_BODY_STATE = {"bytes": 0, "captures": 0, "stopped": None, "lock": threading.Lock()}


def _body_dir(logpath=None):
    """Where to write bodies.jsonl, or None if capture is off or a guard has stopped it."""
    if _BODY_STATE["stopped"]:
        return None
    d = (os.environ.get("METER_BODY_DIR") or "").strip()
    if d.lower() in ("off", "0", "no", "none", "false"):
        return None
    if d:
        return d
    return os.path.dirname(os.path.abspath(logpath)) if logpath else None


def _body_env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)) or default)
    except ValueError:
        return default


def _body_guard(cap_dir, about_to_write):
    """None if capture may proceed, else the reason it must stop. Sets the stop flag once."""
    if _BODY_STATE["stopped"]:
        return _BODY_STATE["stopped"]
    budget = _body_env_int("METER_BODY_BUDGET_MB", 3072) * 1024 * 1024
    if budget > 0 and _BODY_STATE["bytes"] + about_to_write > budget:
        _BODY_STATE["stopped"] = f"budget {budget // (1024*1024)} MB reached"
        return _BODY_STATE["stopped"]
    if _BODY_STATE["captures"] % 100 == 0:
        min_free = _body_env_int("METER_BODY_MIN_FREE_GB", 15)
        try:
            st = os.statvfs(cap_dir)
            free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
        except OSError:
            return None
        if free_gb < min_free:
            _BODY_STATE["stopped"] = (f"only {free_gb:.1f} GB free on the capture filesystem, "
                                      f"below METER_BODY_MIN_FREE_GB={min_free}")
            return _BODY_STATE["stopped"]
    return None


def _capped(obj, raw_len):
    """obj, or a visible truncation marker if this payload exceeds METER_BODY_MAX_KB."""
    cap_kb = _body_env_int("METER_BODY_MAX_KB", 512)
    if cap_kb > 0 and raw_len > cap_kb * 1024:
        return {"_truncated_by_meter": raw_len}
    return obj


def host_local_addrs():
    """Every address that belongs to THIS host, from /proc -- no subprocess, no capability needed.

    Needed because the Docker hairpin rewrites a host-side client's source address to another address
    of the host (the client dials the bridge address, the listener sees the address of the host's
    main interface), which no sensible --client-cidr contains. A packet carrying one of these as its
    source either originated on this host or was NATed by this host's own rules; a container on
    another bridge keeps its own bridge address and is still refused. Returns a set of ip_address
    objects; empty if /proc is not readable, in which case only loopback + --client-cidr + the bind
    addresses are admitted.
    """
    import re
    out = set()
    try:                                               # IPv4: the local table's /32 host LOCAL leaves
        last = None
        for line in open("/proc/net/fib_trie", encoding="utf-8", errors="ignore"):
            m = re.search(r"\|--\s+(\d+\.\d+\.\d+\.\d+)\s*$", line)
            if m:
                last = m.group(1); continue
            if last and "/32 host LOCAL" in line:
                try: out.add(ipaddress.ip_address(last))
                except ValueError: pass
    except OSError:
        pass
    try:                                               # IPv6: /proc/net/if_inet6 is 32 hex chars
        for line in open("/proc/net/if_inet6", encoding="utf-8", errors="ignore"):
            h = line.split()[0]
            if len(h) == 32:
                try: out.add(ipaddress.ip_address(":".join(h[i:i + 4] for i in range(0, 32, 4))))
                except ValueError: pass
    except (OSError, IndexError):
        pass
    # Link-local (169.254/16, fe80::/10) is dropped: it is per-interface, never a NAT target, and it
    # would only add noise to the admitted-set line that the meter prints at start.
    return {a for a in out if not a.is_link_local}


class Meter(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    upstream = ("", 443, True)          # host, port, tls
    logpath = ""
    label = ""
    timeout_s = 1800
    client_nets = ()                    # --client-cidr; empty means "no check at all" (loopback bind)
    client_addrs = frozenset()          # single addresses also admitted: our binds + this host's own
    lock = threading.Lock()
    counters = {"calls": 0, "in": 0, "out": 0, "errors": 0, "refused": 0}

    def log_message(self, fmt, *args):   # keep stdout for the summary line only
        pass

    # --- helpers -------------------------------------------------------------------------
    def _connect(self):
        host, port, tls = self.upstream
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        ctx = ssl.create_default_context() if tls else None
        if proxy:
            pu = urlsplit(proxy)
            conn = (http.client.HTTPSConnection(pu.hostname, pu.port, context=ctx, timeout=self.timeout_s) if tls
                    else http.client.HTTPConnection(pu.hostname, pu.port, timeout=self.timeout_s))
            conn.set_tunnel(host, port)
        else:
            conn = (http.client.HTTPSConnection(host, port, context=ctx, timeout=self.timeout_s) if tls
                    else http.client.HTTPConnection(host, port, timeout=self.timeout_s))
        return conn

    def _record(self, rec):
        with self.lock:
            with open(self.logpath, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec.get("meter_refused"):
                self.counters["refused"] += 1
                return
            u = rec.get("usage") or {}
            self.counters["calls"] += 1
            self.counters["in"] += u.get("prompt_tokens") or u.get("input_tokens") or 0
            self.counters["out"] += u.get("completion_tokens") or u.get("output_tokens") or 0
            if rec.get("status", 0) >= 400 or rec.get("error"):
                self.counters["errors"] += 1

    def _record_bodies(self, rec, cap_dir, req_bytes, resp_obj, resp_frames, resp_len):
        """Append one full-trace record to <METER_BODY_DIR>/bodies.jsonl. See METER_BODY_DIR above.

        MUST NOT be able to fail a call. Capture is instrumentation; a full disk or a bad path is a
        reason to lose the trace, never a reason to lose the run. Everything here is inside one
        try/except that swallows, and it runs after _record so usage.jsonl is already durable.
        """
        try:
            try:
                req = json.loads(req_bytes) if req_bytes else None
            except Exception:
                req = {"_unparsed_text": req_bytes.decode("utf-8", "replace")} if req_bytes else None
            out = {"ts": rec.get("ts"), "label": rec.get("label"), "item": rec.get("item"),
                   "path": rec.get("path"), "model": rec.get("model"), "stream": rec.get("stream"),
                   "status": rec.get("status"), "request_id": rec.get("request_id"),
                   "client_gone": rec.get("client_gone"),
                   "request": _capped(req, len(req_bytes or b"")),
                   "response": _capped(resp_obj, resp_len) if resp_obj is not None else None,
                   "response_frames": _capped(resp_frames, resp_len) if resp_frames else None}
            line = json.dumps(out, ensure_ascii=False) + "\n"
            nbytes = len(line.encode("utf-8"))
            os.makedirs(cap_dir, exist_ok=True)
            # A SEPARATE lock from _record's. usage.jsonl is the accounting record and must never
            # queue behind a multi-megabyte body write on a high-concurrency row.
            with _BODY_STATE["lock"]:
                stop = _body_guard(cap_dir, nbytes)
                if stop:
                    line = json.dumps({"_meter_body_capture_stopped": stop, "ts": rec.get("ts"),
                                       "label": rec.get("label"),
                                       "captured_before_stop": _BODY_STATE["captures"],
                                       "bytes_before_stop": _BODY_STATE["bytes"]},
                                      ensure_ascii=False) + "\n"
                    print(f"  [meter] body capture STOPPED: {stop} "
                          f"(after {_BODY_STATE['captures']} calls, {_BODY_STATE['bytes']} bytes)",
                          flush=True)
                else:
                    _BODY_STATE["bytes"] += nbytes
                _BODY_STATE["captures"] += 1
                with open(os.path.join(cap_dir, "bodies.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(line)
        except Exception:
            pass

    def _write_raw(self, data):
        self.wfile.write(data); self.wfile.flush()

    def _write_chunk(self, chunk):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()

    @classmethod
    def _admits(cls, addr):
        """(ok, reason). Loopback + our own bind addresses + this host's addresses + --client-cidr.

        Split out so it can be exercised without a socket. The loopback arm and the allowance for the
        Docker hairpin's source rewrite are both needed, or the meter refuses its own operator.
        """
        try:
            peer = ipaddress.ip_address(addr)
        except ValueError:
            return False, f"unparseable client address {addr!r}"
        if peer.version == 6 and peer.ipv4_mapped:      # an IPv6 bind shows IPv4 peers as ::ffff:a.b.c.d
            peer = peer.ipv4_mapped
        if peer.is_loopback:
            return True, "loopback"
        if peer in cls.client_addrs:
            return True, "meter bind address or this host's own address"
        for n in cls.client_nets:
            if peer in n:
                return True, f"--client-cidr {n}"
        return False, (f"{peer} is outside the admitted set "
                       f"(loopback, {sorted(str(a) for a in cls.client_addrs)}, "
                       f"{[str(n) for n in cls.client_nets]})")

    @staticmethod
    def _usage_from(obj):
        u = obj.get("usage") if isinstance(obj, dict) else None
        if not u and isinstance(obj, dict) and isinstance(obj.get("response"), dict):   # responses API events
            u = obj["response"].get("usage")
        if not u and isinstance(obj, dict) and isinstance(obj.get("message"), dict):    # Anthropic message_start
            u = obj["message"].get("usage")
        return u if isinstance(u, dict) else None

    # --- the one method ------------------------------------------------------------------
    def do_POST(self):
        self._forward()

    def do_GET(self):
        self._forward()

    def _forward(self):
        # With a non-loopback --bind the meter is reachable by other containers on the host, so
        # clients outside the admitted set are refused before anything is forwarded.
        # THE REFUSAL IS RECORDED. A refusal that leaves no trace is easily read as "the endpoint
        # will not serve this model". It is not counted as a call or an error (no model was asked
        # anything), but it is in the log and in --summary's refused_clients.
        if self.client_nets or self.client_addrs:
            ok, why = self._admits(self.client_address[0])
            if not ok:
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    try: self.rfile.read(n)          # drain, or HTTP/1.1 keep-alive desyncs
                    except Exception: pass
                self._record({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": self.label,
                              "path": self.path, "model": None, "usage": None, "status": 403,
                              "meter_refused": True, "refused_client": self.client_address[0],
                              "client": self.client_address[0],
                              "refuse_reason": why, "request_bytes": n, "latency_s": 0.0})
                self.send_response(403)
                msg = json.dumps({"error": {"message": f"usage_meter: client refused: {why}",
                                            "type": "meter_client_not_admitted"}}).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.send_header("Connection", "close")
                self.end_headers()
                try: self.wfile.write(msg)
                except Exception: pass
                self.close_connection = True
                return
        t0 = time.time()
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        # The agent's body EXACTLY as it sent it, kept before stream_options injection or
        # METER_STRIP_KEYS rewrite it below. Body capture records this one, not the forwarded one:
        # the record has to say what the published system asked for, not what had to be added to make
        # the endpoint accept it. Bound to a name even when capture is off; it costs one reference.
        body_as_sent = body
        model, stream, injected = None, False, False
        cache_marks, body_nocache = [], None
        req_params = {}
        if body and self.command == "POST":
            try:
                req = json.loads(body)
                model = req.get("model")
                stream = bool(req.get("stream"))
                # Request-side parameters worth auditing. Without these a pinned reasoning effort is
                # invisible: a run that sent reasoning_effort=medium and one that forgot it produce
                # identical logs, because only the RESPONSE's usage would be recorded. Both shapes
                # are read: `reasoning_effort` on /chat/completions, `reasoning: {effort}` on
                # /responses. No secret is logged: these are decoding parameters, never keys or
                # message text.
                eff = req.get("reasoning_effort")
                if eff is None and isinstance(req.get("reasoning"), dict):
                    eff = req["reasoning"].get("effort")
                # Claude: output_config.effort on the Anthropic route (a chat route that serves Claude
                # may pass it through as well).
                if eff is None and isinstance(req.get("output_config"), dict):
                    eff = req["output_config"].get("effort")
                req_params["reasoning_effort"] = eff
                for _k in ("temperature", "top_p", "max_tokens", "max_completion_tokens",
                           "max_output_tokens", "n", "seed", "service_tier"):
                    if _k in req:
                        req_params[_k] = req[_k]
                if isinstance(req.get("tools"), list):
                    req_params["n_tools"] = len(req["tools"])
                if stream and self.path.rstrip("/").endswith("/chat/completions") and "stream_options" not in req:
                    req["stream_options"] = {"include_usage": True}
                    body = json.dumps(req).encode("utf-8"); injected = True
                # METER_STRIP_KEYS: comma-separated top-level request keys to remove before
                # forwarding, for an endpoint that rejects a parameter a client library always adds
                # (for example `parallel_tool_calls`, which langchain adds on bind_tools, or a
                # sampling parameter that a reasoning model refuses). Removing it here keeps the
                # agent's own client untouched; the strip is logged per request so it is auditable.
                # Empty (default) strips nothing.
                strip = [k for k in os.environ.get("METER_STRIP_KEYS", "").split(",") if k.strip()]
                removed = [k for k in strip if k in req]
                if removed:
                    for k in removed: req.pop(k, None)
                    body = json.dumps(req).encode("utf-8"); injected = True
                # METER_CLAUDE_CACHE=auto: prompt-caching markers for Claude requests that carry none
                # (see _claude_cache_marks). Off unless set. The capture keeps the request as sent.
                if os.environ.get("METER_CLAUDE_CACHE", "off").strip().lower() == "auto":
                    pre = json.dumps(req).encode("utf-8")
                    marks = _claude_cache_marks(req, self.path)
                    if marks:
                        body_nocache, cache_marks = pre, marks
                        body = json.dumps(req).encode("utf-8")
            except Exception:
                pass
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in HOP_BY_HOP and k.lower() not in METER_ONLY_REQUEST_HEADERS}
        headers["Host"] = self.upstream[0]
        headers["Content-Length"] = str(len(body))
        # METER_ANTHROPIC_BEARER=1: for an Anthropic-shaped route (a path containing /anthropic/) that
        # accepts only a Bearer token, while the anthropic SDK and ChatAnthropic send x-api-key.
        # Rewritten here, on that route only, so no client has to carry the token in a header map. Off
        # unless set.
        if os.environ.get("METER_ANTHROPIC_BEARER", "0") == "1" and "/anthropic/" in self.path:
            _xk = next((k for k in list(headers) if k.lower() == "x-api-key"), None)
            if _xk and not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = "Bearer " + headers.pop(_xk)
        # PER-ITEM MARKER. cost/k is wrong wherever a run RESUMES, and without a marker the log cannot
        # tell which call belonged to which item. Two inert-by-default ways in: an X-Meter-Item
        # request header (read here, never forwarded), or METER_ITEM_FILE, a path the driver rewrites
        # with the id it is on. Either puts `item` on the record, which --group-by item then splits
        # by. Neither changes the request the agent makes.
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": self.label, "path": self.path, "model": model,
               "item": self.headers.get("X-Meter-Item") or _item_from_file(),
               # the source address the meter SAW (post-NAT): this makes the Docker hairpin's source
               # rewrite provable from the log
               "client": self.client_address[0],
               "stream": stream, "usage": None, "status": None, "latency_s": None, "response_model": None,
               "request_id": None, "error": None, "req_params": req_params, "cache_marks": cache_marks,
               "stripped_keys": (removed if body and self.command == "POST" and "removed" in dir() else [])}
        # 429 retry. A rate limit on input tokens per minute that is shared by several users of one
        # endpoint fires on other people's bursts. An agent's own client typically retries twice with
        # sub-second waits, so a burst errors its item. The meter waits it out instead (Retry-After
        # if the endpoint sends one, else METER_429_BASE_WAIT x attempt, cap 120 s) and re-sends the
        # identical request, up to METER_429_RETRIES times (default 8, about 9 minutes of waiting at
        # most). retries_429 / wait_429_s go on the record so a run's timing reads net of the waits.
        # METER_429_RETRIES=0 turns it off. Instrumentation, not method: no agent sees a different
        # response, only a later one.
        max_429 = int(os.environ.get("METER_429_RETRIES", "8") or 0)
        base_wait = float(os.environ.get("METER_429_BASE_WAIT", "15") or 15)
        retries, waited = 0, 0.0
        rec["retries_429"] = 0; rec["wait_429_s"] = 0.0
        cache_retry_done = False
        try:
            while True:
                conn = self._connect()
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                if resp.status == 400 and body_nocache is not None and not cache_retry_done:
                    # Our markers must never fail a call. A 400 costs nothing: re-send once, without the
                    # markers if the error names them (else unchanged, and that answer is relayed).
                    cache_retry_done = True
                    try:
                        errb = resp.read()
                    except Exception:
                        errb = b""
                    conn.close()
                    if b"cache_control" in errb or b"cache control" in errb.lower():
                        body = body_nocache
                        headers["Content-Length"] = str(len(body))
                        rec["cache_marks_dropped"] = errb[:300].decode("utf-8", "replace")
                    continue
                if resp.status != 429 or retries >= max_429:
                    break
                try:
                    resp.read()
                except Exception:
                    pass
                conn.close()
                ra = resp.getheader("Retry-After")
                wait = min(float(ra), 300.0) if ra and ra.replace(".", "", 1).isdigit() else min(base_wait * (retries + 1), 120.0)
                retries += 1; waited += wait
                rec["retries_429"] = retries; rec["wait_429_s"] = round(waited, 1)
                time.sleep(wait)
        except Exception as e:
            rec.update(status=502, error=f"{type(e).__name__}: {e}", latency_s=round(time.time() - t0, 3))
            self._record(rec)
            # An upstream failure is exactly the "harness hit an error, then what" case the trace is
            # for. There is no response to keep, but the request that died is worth the line.
            _cd = _body_dir(self.logpath)
            if _cd:
                self._record_bodies(rec, _cd, body_as_sent, None, [], 0)
            self.send_response(502); self.send_header("Content-Type", "application/json")
            msg = json.dumps({"error": {"message": f"usage_meter upstream failure: {type(e).__name__}: {e}"}}).encode()
            self.send_header("Content-Length", str(len(msg))); self.end_headers(); self.wfile.write(msg)
            return
        rec["status"] = resp.status
        rec["request_id"] = resp.getheader("x-request-id") or _alt_request_id(resp)
        ctype = resp.getheader("Content-Type") or ""
        # A client that has already given up (agents ship read timeouts of 30 s to 120 s) makes every
        # write back to it raise. The call is served and BILLED upstream either way, so that write must
        # not take the accounting record down with it. _to_client swallows the disconnect and flags it,
        # the upstream body is still read to completion so usage is captured, and _record runs in a
        # finally. Without this, such calls leave NO record at all and the run's cost is understated.
        rec["client_gone"] = None

        def _to_client(fn, *a):
            if rec["client_gone"]:
                return
            try:
                fn(*a)
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                rec["client_gone"] = type(e).__name__

        _to_client(self.send_response, resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in HOP_BY_HOP and k.lower() != "content-encoding":
                _to_client(self.send_header, k, v)
        # METER_BODY_DIR state. Resolved once per call so a mid-call env change cannot half-capture.
        cap_dir = _body_dir(self.logpath)
        cap_frames, cap_resp, cap_resp_len = [], None, 0
        # METER_CLAUDE_FLATTEN=1 flattens every Claude reply on the chat route; a comma list (e.g. "haiku") only the
        # Claude models whose name contains one of the parts, so an agent loop can keep its lists (Earth-Agent).
        _fl, _mn = os.environ.get("METER_CLAUDE_FLATTEN", "0").strip().lower(), str(model or "").lower()
        flatten = ("claude" in _mn and self.path.split("?", 1)[0].rstrip("/").endswith("/chat/completions")
                   and (_fl == "1" or (_fl not in ("", "0")
                                       and any(t.strip() and t.strip() in _mn for t in _fl.split(",")))))
        if flatten:
            rec["content_flattened"] = 0
        try:
            if "text/event-stream" in ctype:
                _to_client(self.send_header, "Transfer-Encoding", "chunked"); _to_client(self.end_headers)
                buf = b""
                while True:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    if not flatten:
                        _to_client(self._write_chunk, chunk)
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if flatten:
                            out_line = line
                            if line.strip().startswith(b"data:") and line.strip()[5:].strip() not in (b"", b"[DONE]"):
                                try:
                                    fobj = json.loads(line.strip()[5:])
                                    k = _flatten_chat_obj(fobj)
                                    if k:
                                        rec["content_flattened"] += k
                                        out_line = b"data: " + json.dumps(fobj, ensure_ascii=False).encode("utf-8")
                                except Exception:
                                    pass
                            _to_client(self._write_chunk, out_line + b"\n")
                        line = line.strip()
                        if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
                            try:
                                obj = json.loads(line[5:])
                            except Exception:
                                continue
                            u = self._usage_from(obj)
                            if u:
                                # Merge, keeping earlier non-zero values: an OpenAI stream sends usage once
                                # (some chat routes twice, the second complete), an Anthropic stream
                                # sends input counts in message_start and the output count in message_delta.
                                merged = dict(rec["usage"] or {})
                                for _uk, _uv in u.items():
                                    if _uv or _uk not in merged:
                                        merged[_uk] = _uv
                                rec["usage"] = merged
                            rec["response_model"] = rec["response_model"] or obj.get("model") or (obj.get("response") or {}).get("model")
                            # Already decoded for usage; keeping it is the whole capture.
                            if cap_dir:
                                cap_frames.append(obj)
                                cap_resp_len += len(line)
                if flatten and buf:
                    _to_client(self._write_chunk, buf)
                _to_client(self._write_raw, b"0\r\n\r\n")
            else:
                data = resp.read()
                out_data = data
                if flatten:
                    try:
                        fobj = json.loads(data)
                        k = _flatten_chat_obj(fobj)
                        if k:
                            rec["content_flattened"] += k
                            out_data = json.dumps(fobj, ensure_ascii=False).encode("utf-8")
                    except Exception:
                        pass
                _to_client(self.send_header, "Content-Length", str(len(out_data)))
                _to_client(self.end_headers)
                _to_client(self._write_raw, out_data)
                cap_resp_len = len(data)
                try:
                    obj = json.loads(data)
                    rec["usage"] = self._usage_from(obj)
                    rec["response_model"] = obj.get("model") if isinstance(obj, dict) else None
                    if resp.status >= 400 and isinstance(obj, dict):
                        rec["error"] = json.dumps(obj.get("error") or obj)[:300]
                    if cap_dir:
                        cap_resp = obj
                except Exception:
                    if resp.status >= 400:
                        rec["error"] = data[:300].decode("utf-8", "replace")
                    # A body that will not parse is still the response; keep it as text rather than
                    # lose it, so an error page or a truncated stream is inspectable later.
                    if cap_dir:
                        cap_resp = {"_unparsed_text": data.decode("utf-8", "replace")}
        finally:
            conn.close()
            rec["latency_s"] = round(time.time() - t0, 3)
            rec["stream_usage_injected"] = injected
            self._record(rec)
            if cap_dir:
                self._record_bodies(rec, cap_dir, body_as_sent, cap_resp, cap_frames, cap_resp_len)


# Example rates, USD per 1M tokens (in, out), keyed by model name with dots written as dashes and any
# provider prefix removed (see _price_key). These are the rates the paper's cost figures use. No
# cached-input rate is listed. Each call is priced by its OWN model: one price pair applied to every
# call in a log would misprice the small model by more than an order of magnitude. Load other prices
# with --prices <file> (a JSON file shaped like prices.example.json).
GATEWAY_PRICES_PER_1M = {
    "gpt-5-6-sol": (10.00, 60.00),
    "gpt-5-6-luna": (0.20, 1.80),
    "gpt-5": (1.25, 20.00),
    "gpt-5-mini": (0.45, 2.00),
    "gpt-5-4-mini": (1.50, 9.00),
    "claude-sonnet-4-5": (6.00, 15.00),
    # equal to Anthropic's list prices at the time of the runs
    "claude-opus-5-5": (4.00, 20.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "meta-llama-3-3-70b-instruct": (0.50, 1.50),
    "llama-4-maverick": (0.50, 1.50),
    "qwen3-next-80b-a3b-instruct": (0.15, 1.20),
}
FALLBACK_PRICE_PER_1M = GATEWAY_PRICES_PER_1M["gpt-5-6-sol"]   # unknown model: priced high, and listed

# TWO TARIFFS, BOTH REPORTED.
# `cost_usd` bills every input token at the input rate of the table above. The coding-agent side of
# the comparison prices a cache READ at a TENTH of the input rate:
#     t += (i - k) * in_rate + k * in_rate / 10 + o * out_rate      # i INCLUDES k
# Same endpoint, same model, two different bills, and the gap re-orders benchmarks, because the
# cache share is not uniform (from none to about nine tenths of the input tokens). So --summary
# computes BOTH and names both; `cost_usd` keeps the first meaning.
CACHED_INPUT_RATE_FACTOR = 0.1   # cached input as a multiple of the input rate (--cached-input-factor)

# Anthropic's tariff for runs on a Claude backbone: USD per 1M input, output; cache read, 5-minute write
# and 1-hour write as multiples of the input price. Haiku 5.5 prompts over 100K tokens cost 0.50 / 2.50.
CLAUDE_TARIFF = {
    "claude-opus-5-5": (4.00, 20.00, 0.05, 1.25, 2.0),
    "claude-haiku-5-5": (0.10, 0.50, 0.10, 1.25, 2.0),
}


def _claude_list_cost(rec, i, o, k, kw):
    """List cost of one Claude call (None for other models). i includes k (reads) and kw (writes)."""
    key = _price_key(rec.get("model")) if _price_key(rec.get("model")) in CLAUDE_TARIFF else _price_key(rec.get("response_model"))
    t = CLAUDE_TARIFF.get(key)
    if not t:
        return None
    pin, pout, rmult, w5, w1 = t
    if key == "claude-haiku-5-5" and i > 100_000:
        pin, pout = 0.50, 2.50
    cc = (rec.get("usage") or {}).get("cache_creation") or {}
    w1h = min(int(cc.get("ephemeral_1h_input_tokens") or 0), kw) if isinstance(cc, dict) else 0
    w5m = kw - w1h
    uncached = max(i - k - kw, 0)
    return (uncached * pin + k * pin * rmult + w5m * pin * w5 + w1h * pin * w1 + o * pout) / 1e6


# PROMPT CACHING FOR CLAUDE (METER_CLAUDE_CACHE=auto). Anthropic caches only at explicit markers, and the
# purpose-built agents send none. Caching changes neither the prompt nor the answer, only the bill and
# the latency. Markers are placed where a later request can read them back:
#   system     the end of the leading system prompt when it is at least METER_CACHE_MIN_CHARS long;
#   prev_tail  in a multi-turn request, the last message before the latest assistant turn, i.e. exactly
#              where the previous request of the same conversation ended and was marked (an
#              exact-position read, which also works after a replayed reasoning part, where a
#              top-level automatic marker can miss);
#   tail       the last message of a multi-turn request, or of a single-turn request that offers tools
#              (an agent loop's first turn), so that the next turn can read it.
# Single-turn calls without tools get the system marker only: a marker after content that no later request
# repeats is a pure 25% write surcharge. A request that already carries cache_control is left alone.
# Markers go on text and tool_result parts only; a string content becomes one text part. The record lists
# the markers (cache_marks); bodies.jsonl keeps the request as sent.
#
# METER_CLAUDE_FLATTEN=1. On some chat routes a Claude reply that thought carries its content as a list,
# [{"type": "reasoning", "summary": [{"text": "", "signature": ...}]}, {"type": "text", "text": ...}], and a
# stream sends the reasoning part as list deltas before the text. Clients written for OpenAI's string
# content fail on it (a pydantic error in LiteLLM; `message.content or ""` returning a list). With this
# switch the client receives the text parts joined into one string (the reasoning part carries no text; its
# signature only matters if the client replays the turn), which is the shape an OpenAI model's replies have
# on the same route. Claude models on the chat route only; off unless set; per run, and per model with a
# name list (=haiku), since an agent that replays tool turns may keep the list. bodies.jsonl keeps the reply
# as the endpoint sent it; the record counts the rewrites (content_flattened).
def _flatten_content(c, has_tool_calls=False):
    """List content -> the joined text parts (None when only reasoning came and tool calls carry the turn)."""
    if not isinstance(c, list):
        return c, False
    text = "".join(p.get("text") for p in c if isinstance(p, dict) and p.get("type") == "text"
                   and isinstance(p.get("text"), str))
    return (text if text or not has_tool_calls else None), True


def _flatten_chat_obj(obj):
    """Flatten every choice's message/delta content in a chat-completions body or stream frame; count rewrites."""
    n = 0
    for ch in (obj.get("choices") or []) if isinstance(obj, dict) else []:
        if not isinstance(ch, dict):
            continue
        for key in ("message", "delta"):
            m = ch.get(key)
            if isinstance(m, dict) and isinstance(m.get("content"), list):
                m["content"], done = _flatten_content(m["content"], bool(m.get("tool_calls")))
                if key == "delta" and m["content"] is None:
                    m["content"] = ""
                n += done
    return n


def _has_cache_control(x):
    if isinstance(x, dict):
        return "cache_control" in x or any(_has_cache_control(v) for v in x.values())
    if isinstance(x, list):
        return any(_has_cache_control(v) for v in x)
    return False


def _text_len(content):
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(p.get("text") or "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return 0


def _mark_content(container, key):
    """cache_control on the last text/tool_result part of container[key]; a non-empty str becomes one part."""
    c = container.get(key)
    if isinstance(c, str):
        if not c:
            return False
        container[key] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
        return True
    if isinstance(c, list):
        for part in reversed(c):
            if isinstance(part, dict) and part.get("type") in ("text", "tool_result"):
                part["cache_control"] = {"type": "ephemeral"}
                return True
    return False


def _claude_cache_marks(req, path):
    """Add cache markers to a Claude request in place (see above); return where, [] if none."""
    if "claude" not in str(req.get("model") or "").lower() or _has_cache_control(req):
        return []
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not all(isinstance(m, dict) for m in msgs):
        return []
    p = path.split("?", 1)[0].rstrip("/")
    try:
        min_chars = int(os.environ.get("METER_CACHE_MIN_CHARS", "2048") or 2048)
    except ValueError:
        min_chars = 2048
    marks, start = [], 0
    if p.endswith("/v1/messages"):
        if _text_len(req.get("system")) >= min_chars and _mark_content(req, "system"):
            marks.append("system")
    elif p.endswith("/chat/completions"):
        while start < len(msgs) and msgs[start].get("role") == "system":
            start += 1
        if start and sum(_text_len(m.get("content")) for m in msgs[:start]) >= min_chars \
                and _mark_content(msgs[start - 1], "content"):
            marks.append("system")
    else:
        return []
    asst = [n for n in range(start, len(msgs)) if msgs[n].get("role") == "assistant"]
    last = len(msgs) - 1
    if asst:
        j = asst[-1] - 1
        while j >= start and msgs[j].get("role") == "assistant":
            j -= 1
        if j >= start and _mark_content(msgs[j], "content"):
            marks.append("prev_tail:%d" % j)
        if last > asst[-1] and _mark_content(msgs[last], "content"):
            marks.append("tail:%d" % last)
    elif req.get("tools") and last >= start and msgs[last].get("role") != "assistant" \
            and _mark_content(msgs[last], "content"):
        marks.append("tail:%d" % last)
    return marks



def _tokens(rec):
    """(input, output, cached_input, cache_write) for one record, both API shapes.

    /chat/completions: usage.prompt_tokens + usage.prompt_tokens_details.cached_tokens
    /responses:        usage.input_tokens  + usage.input_tokens_details.cached_tokens
    Claude-shaped:     usage.cache_read_input_tokens (+ cache_creation_input_tokens) when no details
    cached_tokens is a SUBSET of the input count, and is clamped to it here so a malformed record can
    never produce a negative uncached remainder. A record with no details block reads cached=0, so
    its two costs are identical: the endpoint said nothing about a cache.
    """
    u = rec.get("usage") or {}
    if ("input_tokens" in u and "prompt_tokens" not in u and "input_tokens_details" not in u
            and ("cache_read_input_tokens" in u or "cache_creation_input_tokens" in u)):
        # Anthropic Messages usage: input_tokens counts only the UNCACHED input; cache reads and writes
        # are reported beside it, not inside it. A chat route that serves Claude instead puts both
        # inside prompt_tokens, which is the branch below.
        cr = u.get("cache_read_input_tokens") or 0
        cw = u.get("cache_creation_input_tokens") or 0
        return (u.get("input_tokens") or 0) + cr + cw, u.get("output_tokens") or 0, cr, cw
    i = u.get("prompt_tokens") or u.get("input_tokens") or 0
    o = u.get("completion_tokens") or u.get("output_tokens") or 0
    d = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    if not isinstance(d, dict):
        d = {}
    # A Claude-shaped reply on a chat route can carry the cache read at usage TOP level as
    # cache_read_input_tokens / cache_creation_input_tokens, mirrored by the details block. Details
    # win, top level is the fallback, so a reply with only one of the two shapes still reads its cache.
    k = d.get("cached_tokens")
    if k is None:
        k = u.get("cache_read_input_tokens") or 0
    k = min(k or 0, i)
    kw = d.get("cache_write_tokens")
    if kw is None:
        kw = u.get("cache_creation_input_tokens") or 0
    return i, o, k, kw or 0


def _model_prefixes():
    """METER_MODEL_PREFIXES: provider prefixes (lower case, comma list) removed before the price lookup."""
    return [p.strip().lower() for p in os.environ.get("METER_MODEL_PREFIXES", "").split(",") if p.strip()]


def _price_key(name):
    """'<prefix>gpt-5-6-luna', 'gpt-5.6-luna', 'openai/responses/gpt-5.6-sol' -> the price-table key."""
    n = str(name or "").strip().lower().rsplit("/", 1)[-1]
    for pre in _model_prefixes():
        if n.startswith(pre):
            n = n[len(pre):]
            break
    return n.replace(".", "-")


def _alt_request_id(resp):
    """The request id from a provider-specific response header (METER_REQUEST_ID_HEADERS, tried in order)."""
    for h in os.environ.get("METER_REQUEST_ID_HEADERS", "").split(","):
        if h.strip():
            v = resp.getheader(h.strip())
            if v:
                return v
    return None


def load_prices(path):
    """Add or replace per-model prices from a JSON file shaped like prices.example.json."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    for name, p in (doc.get("models") or {}).items():
        GATEWAY_PRICES_PER_1M[_price_key(name)] = (float(p["input"]), float(p["output"]))


def _group_key(rec, field):
    """The value a --group-by field takes on one record. 'effort' reaches into req_params."""
    if field == "effort":
        return str((rec.get("req_params") or {}).get("reasoning_effort"))
    if field == "date":
        return str(rec.get("ts") or "")[:10]
    if field == "model":
        return str(rec.get("response_model") or rec.get("model") or "?")
    return str(rec.get(field)) if rec.get(field) is not None else "(none)"


GROUP_BY_FIELDS = ("label", "item", "model", "response_model", "effort", "path", "status", "date")


def summary(path, in_price=None, out_price=None, paid_items=None, group_by=None,
            cached_factor=CACHED_INPUT_RATE_FACTOR):
    """Totals for a usage log. Each call is priced by its own model at the rate of the price table;
    pass BOTH in_price and out_price to force one rate on every call.

    TWO COSTS, ALWAYS BOTH (see CACHED_INPUT_RATE_FACTOR above):
      cost_usd                        every input token at the full input rate. The headline key
      cost_usd_full_input_rate        every caller reads; the second name is the same number.
      cost_usd_cached_input_at_tenth  cache reads at cached_factor x the input rate, the rule the
                                      coding-agent side is priced by, so the two sides can be compared
                                      on one tariff. cost_rules says in words what each one did.

    DENOMINATORS: paid_items is what THIS run actually paid for (k minus whatever a resume found on
    disk). The log cannot know it, so it is passed in; without it the per-item fields are null rather
    than a cost/k that is silently wrong. group_by splits everything by one record field.

    Refused clients (meter_refused) are logged but are NOT calls and NOT errors: nothing was asked of
    a model. They are counted separately under refused_clients.
    """
    calls = tin = tout = errors = 0; secs = 0.0; models = {}; retries_429 = 0; wait_429 = 0.0
    tcached = tcache_write = 0
    cost = cost_cached = cost_claude = 0.0; unpriced = set(); forced = in_price is not None and out_price is not None
    refused = 0; refusals = {}
    groups = {}
    if group_by and group_by not in GROUP_BY_FIELDS:
        raise ValueError(f"--group-by {group_by}: expected one of {', '.join(GROUP_BY_FIELDS)}")
    for line in open(path, encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("meter_refused"):
            refused += 1
            refusals[str(r.get("refused_client"))] = refusals.get(str(r.get("refused_client")), 0) + 1
            continue
        calls += 1; secs += r.get("latency_s") or 0
        retries_429 += r.get("retries_429") or 0; wait_429 += r.get("wait_429_s") or 0
        i, o, k, kw = _tokens(r)
        tin += i; tout += o; tcached += k; tcache_write += kw
        if (r.get("status") or 0) >= 400 or r.get("error"):
            errors += 1
        m = r.get("response_model") or r.get("model") or "?"
        if forced:
            pi, po = in_price, out_price
        else:
            pi, po = GATEWAY_PRICES_PER_1M.get(_price_key(r.get("model")))  or GATEWAY_PRICES_PER_1M.get(_price_key(r.get("response_model"))) or (None, None)
            if pi is None:
                pi, po = FALLBACK_PRICE_PER_1M
                if i or o:
                    unpriced.add(str(r.get("model") or m))
        c = i / 1e6 * pi + o / 1e6 * po; cost += c
        cl = _claude_list_cost(r, i, o, k, kw)
        if cl is not None:
            cost_claude += cl
        # the cached-input rule, term for term: (i - k) at pi, k at pi x cached_factor, o at po
        cc = (i - k) / 1e6 * pi + k / 1e6 * pi * cached_factor + o / 1e6 * po; cost_cached += cc
        d = models.setdefault(m, {"calls": 0, "in": 0, "out": 0, "cached_in": 0, "cost_usd": 0.0,
                                  "cost_usd_cached_input_at_tenth": 0.0})
        d["calls"] += 1; d["in"] += i; d["out"] += o; d["cached_in"] += k
        d["cost_usd"] = round(d["cost_usd"] + c, 4)
        d["cost_usd_cached_input_at_tenth"] = round(d["cost_usd_cached_input_at_tenth"] + cc, 4)
        if group_by:
            g = groups.setdefault(_group_key(r, group_by),
                                  {"calls": 0, "in": 0, "out": 0, "cached_in": 0, "errors": 0,
                                   "model_seconds": 0.0, "cost_usd": 0.0,
                                   "cost_usd_cached_input_at_tenth": 0.0})
            g["calls"] += 1; g["in"] += i; g["out"] += o; g["cached_in"] += k
            g["errors"] += 1 if ((r.get("status") or 0) >= 400 or r.get("error")) else 0
            g["model_seconds"] = round(g["model_seconds"] + (r.get("latency_s") or 0), 1)
            g["cost_usd"] = round(g["cost_usd"] + c, 4)
            g["cost_usd_cached_input_at_tenth"] = round(g["cost_usd_cached_input_at_tenth"] + cc, 4)
    n_paid = int(paid_items) if paid_items not in (None, "") else None
    per = (lambda v: round(v / n_paid, 4)) if n_paid else (lambda v: None)
    out = {"calls": calls, "errors": errors, "input_tokens": tin, "output_tokens": tout, "model_seconds": round(secs, 1),
           "cost_usd": round(cost, 4),
           "prices_per_1M": ({"in": in_price, "out": out_price} if forced else "per model, from the price table (GATEWAY_PRICES_PER_1M)"),
           "unpriced_models_at_sol_rate": sorted(unpriced), "by_model": models,
           # 429s the meter waited out (not errors: the request was re-sent and answered); the seconds
           # are inside model_seconds, so subtract them for a timing net of the shared rate limiter.
           "retries_429": retries_429, "wait_429_s": round(wait_429, 1),
           # --- the two tariffs, both named. cost_usd above is the first of these, unchanged. ---
           "cost_usd_full_input_rate": round(cost, 4),
           "cost_usd_cached_input_at_tenth": round(cost_cached, 4),
           # Claude calls only, at Anthropic's tariff (CLAUDE_TARIFF): cache reads at 0.05x (Opus 5.5) or
           # 0.1x (Haiku 5.5), cache writes at 1.25x (5 minutes) or 2x (1 hour); other models add nothing.
           "cost_usd_claude_list": round(cost_claude, 4),
           "cached_input_tokens": tcached, "uncached_input_tokens": tin - tcached,
           "cache_write_tokens": tcache_write,
           "cache_share_of_input": (round(tcached / tin, 4) if tin else None),
           "cached_input_rate_factor": cached_factor,
           "cost_rules": {
               "cost_usd / cost_usd_full_input_rate":
                   "in/1e6*pi + out/1e6*po -- every input token at the input rate of the price table",
               "cost_usd_cached_input_at_tenth":
                   f"(in-cached)/1e6*pi + cached/1e6*pi*{cached_factor} + out/1e6*po -- cached input at "
                   "a fraction of the input rate, the rule the coding-agent side is priced by"},
           # --- denominators: cost/k is wrong wherever the run resumed. ---
           "paid_items": n_paid,
           "cost_usd_per_paid_item": per(cost),
           "cost_usd_cached_per_paid_item": per(cost_cached),
           "calls_per_paid_item": (round(calls / n_paid, 3) if n_paid else None),
           "model_seconds_per_paid_item": (round(secs / n_paid, 1) if n_paid else None),
           # --- clients the meter turned away: logged, never counted as calls or errors. ---
           "refused_clients": refused, "refused_clients_by_address": refusals}
    if group_by:
        out["group_by"] = group_by
        out["by_" + group_by] = groups
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", help="https://<endpoint-host> (scheme and host only)")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--log", help="JSONL, one record per call")
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout", type=int, default=1800, help="upstream read timeout, seconds (reasoning calls run long)")
    # An agent that runs inside a container (the sidecar network jail) cannot reach a meter on
    # 127.0.0.1. --bind is repeatable so the meter can also listen on the Docker bridge address; any
    # non-loopback bind REQUIRES --client-cidr, so the meter is never an open relay to other
    # containers on the host. Same shape as egress_proxy.py.
    ap.add_argument("--bind", action="append", default=None,
                    help="address to listen on, repeatable (default 127.0.0.1). A non-loopback bind requires --client-cidr")
    ap.add_argument("--client-cidr", action="append", default=None,
                    help="CIDR allowed to use this meter, repeatable; required with a non-loopback --bind")
    # Loopback, our own bind addresses and this host's own addresses are admitted ON TOP of
    # --client-cidr, because the Docker hairpin SNATs a host-side client to another address of the
    # host and the resulting 403 is indistinguishable from a refusal by the endpoint. --no-host-addrs
    # drops the last of those three if a run needs the narrowest possible set.
    ap.add_argument("--no-host-addrs", action="store_true",
                    help="do NOT admit this host's own addresses (loopback and the bind addresses stay admitted)")
    ap.add_argument("--summary", help="summarise this usage log and exit")
    ap.add_argument("--in-price", type=float, default=None, help="USD per 1M input tokens for --summary; with --out-price, forces one rate on every call (default: each call at its model's rate in the price table)")
    ap.add_argument("--out-price", type=float, default=None, help="USD per 1M output tokens for --summary (see --in-price)")
    ap.add_argument("--paid-items", type=int, default=None,
                    help="how many items THIS run actually paid for (k minus what a resume found on disk); "
                         "makes --summary report cost_usd_per_paid_item. Without it those fields are null")
    ap.add_argument("--group-by", choices=GROUP_BY_FIELDS, default=None,
                    help="also split calls, tokens and both costs by this record field")
    ap.add_argument("--cached-input-factor", type=float, default=CACHED_INPUT_RATE_FACTOR,
                    help=f"cached input priced at this multiple of the input rate in "
                         f"cost_usd_cached_input_at_tenth (default {CACHED_INPUT_RATE_FACTOR})")
    ap.add_argument("--prices", default=None,
                    help="JSON file of per-model prices (shape of prices.example.json), loaded over the "
                         "built-in table; METER_PRICES names a default file")
    a = ap.parse_args()
    prices = a.prices or os.environ.get("METER_PRICES")
    if prices:
        load_prices(prices)
    if a.summary:
        print(json.dumps(summary(a.summary, a.in_price, a.out_price, paid_items=a.paid_items,
                                 group_by=a.group_by, cached_factor=a.cached_input_factor), indent=1)); return 0
    if not (a.upstream and a.log):
        ap.error("--upstream and --log are required (or --summary)")
    u = urlsplit(a.upstream)
    Meter.upstream = (u.hostname, u.port or (443 if u.scheme == "https" else 80), u.scheme == "https")
    Meter.logpath = a.log; Meter.label = a.label; Meter.timeout_s = a.timeout
    os.makedirs(os.path.dirname(os.path.abspath(a.log)) or ".", exist_ok=True)
    import threading
    binds = a.bind or ["127.0.0.1"]
    nonloopback = [b for b in binds if not ipaddress.ip_address(b).is_loopback]
    if nonloopback and not a.client_cidr:
        ap.error(f"--bind {nonloopback[0]} is not loopback, so --client-cidr is required "
                 f"(otherwise any container on this host could use the meter)")
    Meter.client_nets = [ipaddress.ip_network(c, strict=False) for c in (a.client_cidr or [])]
    extra = {ipaddress.ip_address(b) for b in binds}
    if not a.no_host_addrs:
        extra |= host_local_addrs()
    Meter.client_addrs = frozenset(extra)
    if Meter.client_nets or Meter.client_addrs:
        # The resolved admitted set, printed where it can be read back (meter.out). Not in
        # usage.jsonl: every line there is a call, and a header line would inflate the count.
        print(f"  usage meter admits: loopback, cidrs {[str(n) for n in Meter.client_nets]}, "
              f"addresses {sorted(str(x) for x in Meter.client_addrs)}"
              f"{' (--no-host-addrs)' if a.no_host_addrs else ''}", flush=True)

    servers = []
    for b in binds:
        s = ThreadingHTTPServer((b, a.port), Meter)
        s.daemon_threads = True
        servers.append(s)
        print(f"  usage meter on http://{b}:{a.port} -> {a.upstream}  log {a.log}"
              f"{'  (upstream via ' + os.environ.get('HTTPS_PROXY', '') + ')' if os.environ.get('HTTPS_PROXY') else ''}"
              f"{'  clients ' + ','.join(a.client_cidr) if a.client_cidr else ''}", flush=True)
    try:
        for s in servers[1:]:
            threading.Thread(target=s.serve_forever, daemon=True).start()
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print(f"  usage meter: {Meter.counters}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
