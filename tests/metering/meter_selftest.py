"""Zero-cost self-test of usage_meter.py: no model endpoint, no spend.

Scenarios A-F run against a dummy upstream (a local HTTP server answering with a fixed usage block);
G and H summarise logs. Nothing here dials anything off this host.

  A normal non-streaming call            -> record written, body relayed intact, req_params captured
  B client disconnects before the reply  -> record STILL written, client_gone set, usage captured
  C normal streaming (SSE) call          -> record written with usage from the final event
  D client disconnects mid-stream        -> record STILL written, client_gone set, usage captured
  E per-item markers                     -> an X-Meter-Item header and METER_ITEM_FILE put `item` on
                                            the record, the header wins when both are present, and the
                                            header never reaches the upstream
  F a refused client                     -> a source address outside the admitted set gets 403 on the
                                            wire AND a record with meter_refused=true (a refusal that
                                            leaves no record is read as a refusal by the endpoint)
  G --summary on the wire log            -> the two tariffs named side by side, cache share,
                                            --paid-items denominators, --group-by item, the refusal
                                            counted apart from calls
  H --summary on a synthetic log         -> the tariff arithmetic on every usage shape the meter
                                            reads (chat details block, /responses details block,
                                            Claude-shaped top-level cache fields, no details, and
                                            cached > input clamped), per-model pricing, a provider
                                            prefix removed by METER_MODEL_PREFIXES, unpriced models
                                            listed and priced high

F drives the handler class in-process over a socketpair with the peer address injected. That is not a
shortcut around the wire: the refusal is decided on the SOURCE address and loopback is exempt by
design, so no client on this host can be refused by a loopback-bound meter, and the only real-socket
route (a bridge bind plus a source bound to a second local address) depends on the machine's
interfaces. The socketpair path runs the same _forward -> _admits -> 403 -> _record code and the
response bytes are checked as the client would read them. The admission rule is also asserted
directly, including the Docker hairpin case (a host-side client arrives SNATed to the host's own
address).

    python3 tests/metering/meter_selftest.py        # METER_PY=<path> tests another copy of the meter
"""
import importlib.util
import ipaddress
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

METER = os.environ.get("METER_PY") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "compare", "metering", "usage_meter.py")
# A provider prefix in front of the model name, removed before the price lookup (scenarios E, G, H).
PREFIX = "route-"
os.environ["METER_MODEL_PREFIXES"] = PREFIX
# The upstream answers every call with this. cached_tokens is a SUBSET of prompt_tokens, the
# convention the meter's cached-input rule assumes.
BODY = {"id": "resp_1", "model": "dummy-model-echo",
        "usage": {"prompt_tokens": 123, "completion_tokens": 45,
                  "prompt_tokens_details": {"cached_tokens": 100}}}
SEEN_ITEM_HEADERS = []      # what the upstream saw of X-Meter-Item: must stay all-None


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def load_meter_module():
    spec = importlib.util.spec_from_file_location("usage_meter_under_test", METER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        SEEN_ITEM_HEADERS.append(self.headers.get("X-Meter-Item"))
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        delay = float(self.headers.get("X-Delay") or 0)
        if self.path.endswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(3):
                ev = b"data: " + json.dumps({"model": "dummy-model-echo", "delta": i}).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(ev), ev)); self.wfile.flush()
                time.sleep(delay)
            last = b"data: " + json.dumps(BODY).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(last), last))
            done = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(done), done))
            self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
            return
        time.sleep(delay)
        data = json.dumps(BODY).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def call(port, path, payload, *, delay=0.0, hangup_after=None, item=None):
    """Raw-socket client so we can hang up deliberately. Returns the bytes we managed to read."""
    req_body = json.dumps(payload).encode()
    marker = f"X-Meter-Item: {item}\r\n" if item else ""
    head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{marker}"
            f"X-Delay: {delay}\r\nContent-Length: {len(req_body)}\r\nConnection: close\r\n\r\n").encode()
    s = socket.create_connection(("127.0.0.1", port), timeout=30)
    s.sendall(head + req_body)
    if hangup_after is not None:
        time.sleep(hangup_after)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        s.close()
        return b""
    out = b""
    while True:
        try:
            chunk = s.recv(65536)
        except socket.timeout:
            break
        if not chunk:
            break
        out += chunk
    s.close()
    return out


def main():
    up_port, meter_port = free_port(), free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", up_port), Upstream)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    work = tempfile.mkdtemp(prefix="meter_selftest_")
    log = os.path.join(work, "usage.jsonl")
    item_file = os.path.join(work, "current_item")          # E: absent until scenario E writes it
    env = dict(os.environ); env.pop("HTTPS_PROXY", None); env.pop("https_proxy", None)
    env["METER_ITEM_FILE"] = item_file
    meter = subprocess.Popen(
        [sys.executable, METER, "--upstream", f"http://127.0.0.1:{up_port}",
         "--port", str(meter_port), "--log", log, "--label", "selftest"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", meter_port), timeout=0.5).close(); break
        except OSError:
            time.sleep(0.1)

    payload = {"model": "dummy-model-echo", "messages": [{"role": "user", "content": "hi"}],
               "reasoning_effort": "medium", "temperature": 1.0}
    payload_responses = {"model": "dummy-model-echo", "input": "hi",
                         "reasoning": {"effort": "high", "summary": "auto"}}
    payload_stream = dict(payload, stream=True)
    payload_luna = dict(payload, model=PREFIX + "gpt-5-6-luna")        # a PRICED model, for G

    a = call(meter_port, "/v1/chat/completions", payload, delay=0.2)
    call(meter_port, "/v1/chat/completions", payload_responses, delay=2.0, hangup_after=0.3)
    c = call(meter_port, "/v1/stream", payload_stream, delay=0.1)
    call(meter_port, "/v1/stream", payload_stream, delay=1.5, hangup_after=0.3)
    # E: two calls marked q1 by header, then the file says q3 -- one call with header q2 (header
    # wins), one with no header (the file marks it q3)
    e1 = call(meter_port, "/v1/chat/completions", payload_luna, item="q1")
    e2 = call(meter_port, "/v1/stream", dict(payload_luna, stream=True), item="q1")
    with open(item_file, "w") as fh:
        fh.write("q3\n")
    e3 = call(meter_port, "/v1/chat/completions", payload_luna, item="q2")
    e4 = call(meter_port, "/v1/chat/completions", payload_luna)

    # the mid-stream hang-up keeps draining upstream after the client is gone, so wait for its
    # record rather than guessing a sleep
    deadline = time.time() + 25
    while time.time() < deadline:
        try:
            if sum(1 for _ in open(log)) >= 8:
                break
        except OSError:
            pass
        time.sleep(0.25)
    time.sleep(0.5)
    meter.terminate()
    try:
        meter.wait(timeout=10)
    except subprocess.TimeoutExpired:
        meter.kill()
    meter_out = meter.stdout.read()
    srv.shutdown()

    recs = [json.loads(l) for l in open(log)]
    print(f"records written: {len(recs)} (expected 8)")
    for r in recs:
        print(" ", json.dumps({k: r.get(k) for k in
              ("path", "status", "usage", "client_gone", "req_params", "latency_s", "stream", "item")}))

    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS  " if cond else "  FAIL  ") + msg)
        ok = ok and cond

    check(len(recs) == 8, "all eight calls produced a record (B and D must not be lost)")
    if len(recs) == 8:
        base = [r for r in recs if r.get("item") is None]

        # records land in COMPLETION order, not call order: identify them by scenario
        def pick(stream, gone):
            m = [r for r in base if bool(r["stream"]) == stream and bool(r["client_gone"]) == gone]
            return m[0] if m else {"usage": None, "client_gone": None, "req_params": {}}
        A, B = pick(False, False), pick(False, True)
        C, D = pick(True, False), pick(True, True)
        check(b'"resp_1"' in a, "A: the normal client still receives the upstream body intact")
        check(A["usage"] == BODY["usage"] and not A["client_gone"], "A: usage recorded, client_gone unset")
        check(A["req_params"].get("reasoning_effort") == "medium",
              "A: chat/completions reasoning_effort captured from the request")
        check(bool(B["client_gone"]), f"B: disconnect flagged (client_gone={B['client_gone']})")
        check(B["usage"] == BODY["usage"], "B: usage of the BILLED call still recorded after the hang-up")
        check(B["req_params"].get("reasoning_effort") == "high",
              "B: /responses reasoning.effort captured from the request")
        check(b"[DONE]" in c, "C: the streaming client still receives the full stream")
        check(C["usage"] == BODY["usage"] and not C["client_gone"], "C: streamed usage recorded")
        check(bool(D["client_gone"]), f"D: mid-stream disconnect flagged (client_gone={D['client_gone']})")
        check(D["usage"] == BODY["usage"], "D: usage still recovered by draining the stream upstream")

        # ---- E: per-item markers
        by_item = Counter(r["item"] for r in recs if r.get("item"))
        check(by_item == {"q1": 2, "q2": 1, "q3": 1},
              f"E: X-Meter-Item marks records (q1 x2, q2 x1) and METER_ITEM_FILE marks the unmarked call (q3); got {dict(by_item)}")
        check(all(r["usage"] == BODY["usage"] for r in recs if r.get("item")),
              "E: marked calls are metered like any other (usage on every one)")
        check(b'"resp_1"' in e1 and b"[DONE]" in e2 and b'"resp_1"' in e3 and b'"resp_1"' in e4,
              "E: marked calls are relayed intact")
        check(all(h is None for h in SEEN_ITEM_HEADERS) and len(SEEN_ITEM_HEADERS) == 8,
              f"E: the X-Meter-Item header is read by the meter and NEVER forwarded (upstream saw {SEEN_ITEM_HEADERS})")
        check(all(r["client"] == "127.0.0.1" for r in recs),
              "E: every record carries `client`, the source address the meter saw")

    # ---- F: a refused client. The rule first, without a socket.
    um = load_meter_module()
    M = um.Meter
    M.logpath = log; M.label = "selftest"
    M.client_nets = [ipaddress.ip_network("192.0.2.0/24")]     # TEST-NET-1: no real client is in it
    M.client_addrs = frozenset()
    check(M._admits("127.0.0.1")[0] and M._admits("::1")[0] and M._admits("::ffff:127.0.0.1")[0],
          "F: loopback is always admitted (IPv4, IPv6, and v4-mapped as an IPv6 bind reports it)")
    check(M._admits("192.0.2.7") == (True, "--client-cidr 192.0.2.0/24"), "F: a --client-cidr address is admitted, reason names the CIDR")
    check(M._admits("203.0.113.9")[0] is False and "outside the admitted set" in M._admits("203.0.113.9")[1],
          "F: an address outside the set is refused, with a reason")
    M.client_addrs = frozenset({ipaddress.ip_address("198.51.100.4")})
    check(M._admits("198.51.100.4") == (True, "meter bind address or this host's own address"),
          "F: a bind address / this host's own address is admitted (the Docker hairpin SNAT case)")
    check(M._admits("not-an-ip")[0] is False, "F: an unparseable peer address is refused")
    M.client_addrs = frozenset()

    # Then the wire: the same handler over a socketpair, peer address injected.
    n_before = sum(1 for _ in open(log))
    srv_side, client_side = socket.socketpair()
    f_body = json.dumps(payload).encode()
    client_side.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: meter.test\r\n"
                         f"Content-Type: application/json\r\nContent-Length: {len(f_body)}\r\n\r\n").encode() + f_body)
    t = threading.Thread(target=lambda: M(srv_side, ("203.0.113.9", 4321), None), daemon=True)
    t.start(); t.join(10)
    srv_side.close()
    resp = b""
    client_side.settimeout(5)
    while True:
        try:
            chunk = client_side.recv(65536)
        except (socket.timeout, OSError):
            break
        if not chunk:
            break
        resp += chunk
    client_side.close()
    check(not t.is_alive(), "F: the handler returned (no hang on a refused client)")
    check(resp.startswith(b"HTTP/1.1 403"), f"F: the refused client gets 403 on the wire (got {resp[:24]!r})")
    check(b"meter_client_not_admitted" in resp and b"usage_meter: client refused" in resp,
          "F: the 403 body names the METER as the refuser, so it cannot be read as a verdict of the endpoint")
    recs2 = [json.loads(l) for l in open(log)]
    check(len(recs2) == n_before + 1, f"F: the refusal wrote exactly one record {n_before} -> {len(recs2)}")
    F = recs2[-1] if len(recs2) == n_before + 1 else {}
    check(F.get("meter_refused") is True and F.get("status") == 403,
          f"F: record has meter_refused=true and status 403 (got {F.get('meter_refused')}, {F.get('status')})")
    check(F.get("refused_client") == "203.0.113.9" and F.get("client") == "203.0.113.9",
          "F: record names the refused source address")
    check("outside the admitted set" in str(F.get("refuse_reason")) and "192.0.2.0/24" in str(F.get("refuse_reason")),
          "F: record carries the reason, with the admitted set spelled out")
    check(F.get("usage") is None and F.get("model") is None and F.get("label") == "selftest",
          "F: no usage and no model on a refusal -- nothing was asked of anything")

    # ---- G: --summary on the wire log, through the CLI
    def cli(*args):
        p = subprocess.run([sys.executable, METER, "--summary", log, *args], capture_output=True, text=True)
        parsed = None
        if p.returncode == 0 and p.stdout.lstrip().startswith("{"):
            try:
                parsed = json.loads(p.stdout)
            except Exception:
                parsed = None
        return p.returncode, parsed, p.stderr

    prices = um.GATEWAY_PRICES_PER_1M
    check("gpt-5-6-sol" in prices and "gpt-5-6-luna" in prices, "G: the price table carries sol and luna (the two models this log prices by)")
    rc, S, err = cli("--paid-items", "3", "--group-by", "item")
    check(rc == 0 and S is not None, f"G: --summary --paid-items 3 --group-by item runs (rc={rc}) {err[-300:] if rc else ''}")
    if S:
        pi_s, po_s = prices["gpt-5-6-sol"]; pi_l, po_l = prices["gpt-5-6-luna"]
        i, o, k = 123, 45, 100
        f = um.CACHED_INPUT_RATE_FACTOR
        # independent arithmetic: 4 calls on the unpriced dummy (sol's rate, listed) + 4 on luna
        full = 4 * (i * pi_s + o * po_s) / 1e6 + 4 * (i * pi_l + o * po_l) / 1e6
        cached = (4 * ((i - k) * pi_s + k * pi_s * f + o * po_s) / 1e6
                  + 4 * ((i - k) * pi_l + k * pi_l * f + o * po_l) / 1e6)
        check(S["calls"] == 8 and S["errors"] == 0, f"G: 8 calls, 0 errors (got {S['calls']}, {S['errors']})")
        check(S["refused_clients"] == 1 and S["refused_clients_by_address"] == {"203.0.113.9": 1},
              "G: the refusal is counted apart from calls and errors, by address")
        check(S["input_tokens"] == 8 * i and S["output_tokens"] == 8 * o, "G: token totals")
        check(S["cached_input_tokens"] == 8 * k and S["uncached_input_tokens"] == 8 * (i - k)
              and S["cache_share_of_input"] == round(8 * k / (8 * i), 4),
              "G: cached tokens read from prompt_tokens_details; cache share reported")
        check(abs(S["cost_usd"] - round(full, 4)) < 1e-9 and S["cost_usd_full_input_rate"] == S["cost_usd"],
              f"G: cost_usd = every input token at the full rate, the headline (got {S['cost_usd']}, want {round(full, 4)})")
        check(abs(S["cost_usd_cached_input_at_tenth"] - round(cached, 4)) < 1e-9,
              f"G: cost_usd_cached_input_at_tenth = the cached-input rule (got {S['cost_usd_cached_input_at_tenth']}, want {round(cached, 4)})")
        check(S["cost_usd_cached_input_at_tenth"] < S["cost_usd"], "G: the two tariffs differ, and the cached one is the lower")
        check(S["cached_input_rate_factor"] == f and
              set(S["cost_rules"]) == {"cost_usd / cost_usd_full_input_rate", "cost_usd_cached_input_at_tenth"},
              "G: both rules are named in words on the summary")
        check(S["unpriced_models_at_sol_rate"] == ["dummy-model-echo"],
              "G: the unpriced dummy model is LISTED and priced at sol's rate; luna is priced at its own")
        check(S["paid_items"] == 3 and abs(S["cost_usd_per_paid_item"] - round(full / 3, 4)) < 1e-9
              and abs(S["cost_usd_cached_per_paid_item"] - round(cached / 3, 4)) < 1e-9
              and S["calls_per_paid_item"] == round(8 / 3, 3),
              "G: --paid-items 3 -> per-paid-item denominators on BOTH tariffs and on calls")
        bi = S.get("by_item") or {}
        check(S.get("group_by") == "item" and {kk: v["calls"] for kk, v in bi.items()} == {"(none)": 4, "q1": 2, "q2": 1, "q3": 1},
              f"G: --group-by item splits calls by marker (got {({kk: v.get('calls') for kk, v in bi.items()})})")
        q1 = bi.get("q1", {})
        check(q1.get("cached_in") == 2 * k and q1.get("in") == 2 * i and "cost_usd_cached_input_at_tenth" in q1 and "cost_usd" in q1,
              "G: a per-item row carries tokens, cached tokens and both tariffs")
    rc2, S2, _ = cli()
    check(rc2 == 0 and S2 is not None and S2["paid_items"] is None and S2["cost_usd_per_paid_item"] is None
          and S2["cost_usd_cached_per_paid_item"] is None and S2["calls_per_paid_item"] is None,
          "G: without --paid-items the per-item fields are null, not a silently wrong cost/k")
    rc3, _, _ = cli("--group-by", "bogus")
    check(rc3 != 0, "G: --group-by of an unknown field is refused")

    # ---- H: the tariff arithmetic on every usage shape, on a synthetic log
    def R(**kw):
        base_rec = {"ts": "2000-01-01T00:00:00", "label": "syn", "path": "/x", "status": 200,
                    "latency_s": 1.0, "response_model": None, "req_params": {}}
        base_rec.update(kw)
        return base_rec
    rows = [
        R(model=PREFIX + "gpt-5-6-sol",                                        # chat shape
          usage={"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 800}}),
        R(model=PREFIX + "gpt-5-6-luna",                                       # /responses shape
          usage={"input_tokens": 1_000_000, "output_tokens": 100_000, "input_tokens_details": {"cached_tokens": 500_000}}),
        R(model=PREFIX + "deepseek-v4-pro",                                    # Claude-shaped, unpriced
          usage={"prompt_tokens": 2000, "completion_tokens": 0, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 300}),
        R(model=PREFIX + "gpt-5-6-sol",                                        # malformed: cached > input
          usage={"prompt_tokens": 100, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 500}}),
        R(model=None, usage=None, status=403, meter_refused=True, refused_client="198.51.100.9",
          client="198.51.100.9", refuse_reason="x"),                              # a refusal
        R(model=PREFIX + "gpt-5-6-sol",                                        # no cache information at all
          usage={"prompt_tokens": 500, "completion_tokens": 10}),
    ]
    syn = os.path.join(work, "synthetic.jsonl")
    with open(syn, "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    ps, pl, f = prices["gpt-5-6-sol"], prices["gpt-5-6-luna"], um.CACHED_INPUT_RATE_FACTOR
    c1 = (1000 * ps[0] + 100 * ps[1]) / 1e6;        cc1 = (200 * ps[0] + 800 * ps[0] * f + 100 * ps[1]) / 1e6
    c2 = (1e6 * pl[0] + 1e5 * pl[1]) / 1e6;         cc2 = (5e5 * pl[0] + 5e5 * pl[0] * f + 1e5 * pl[1]) / 1e6
    c3 = (2000 * ps[0]) / 1e6;                      cc3 = (1000 * ps[0] + 1000 * ps[0] * f) / 1e6
    c4 = (100 * ps[0]) / 1e6;                       cc4 = (0 * ps[0] + 100 * ps[0] * f) / 1e6
    c6 = (500 * ps[0] + 10 * ps[1]) / 1e6;          cc6 = c6
    H = um.summary(syn, paid_items=5)
    check(H["calls"] == 5 and H["errors"] == 0 and H["refused_clients"] == 1, "H: five calls priced, one refusal set aside")
    check(abs(H["cost_usd"] - round(c1 + c2 + c3 + c4 + c6, 4)) < 1e-9,
          f"H: full-rate total over chat, /responses, Claude-shaped, malformed and detail-less records (got {H['cost_usd']}, want {round(c1 + c2 + c3 + c4 + c6, 4)})")
    check(abs(H["cost_usd_cached_input_at_tenth"] - round(cc1 + cc2 + cc3 + cc4 + cc6, 4)) < 1e-9,
          f"H: cached-at-a-tenth total: prompt_tokens_details, input_tokens_details, top-level cache_read_input_tokens, the clamp and no-details all read (got {H['cost_usd_cached_input_at_tenth']}, want {round(cc1 + cc2 + cc3 + cc4 + cc6, 4)})")
    check(H["cached_input_tokens"] == 800 + 500_000 + 1000 + 100 and H["cache_write_tokens"] == 300
          and H["uncached_input_tokens"] == (1000 + 1_000_000 + 2000 + 100 + 500) - (800 + 500_000 + 1000 + 100),
          "H: cached tokens summed across both API shapes and the Claude fields; cached > input clamped to input; cache writes summed")
    check(H["cache_share_of_input"] == round(501_900 / 1_003_600, 4), "H: cache share over all input")
    check(H["unpriced_models_at_sol_rate"] == [PREFIX + "deepseek-v4-pro"], "H: the unknown model is priced at sol's rate and LISTED")
    sol = H["by_model"].get(PREFIX + "gpt-5-6-sol", {})
    check(sol.get("calls") == 3 and sol.get("cached_in") == 900 and "cost_usd_cached_input_at_tenth" in sol,
          "H: by_model splits calls and cached tokens per model, both tariffs per model")
    check(H["paid_items"] == 5 and abs(H["cost_usd_per_paid_item"] - round((c1 + c2 + c3 + c4 + c6) / 5, 4)) < 1e-9
          and abs(H["cost_usd_cached_per_paid_item"] - round((cc1 + cc2 + cc3 + cc4 + cc6) / 5, 4)) < 1e-9,
          "H: paid_items=5 denominators on both tariffs")
    one = os.path.join(work, "one.jsonl")
    with open(one, "w") as fh:
        fh.write(json.dumps(rows[-1]) + "\n")
    H1 = um.summary(one)
    check(H1["cost_usd"] == H1["cost_usd_cached_input_at_tenth"] and H1["cache_share_of_input"] == 0.0,
          "H: a record with no cache information costs the same on both tariffs (the endpoint said nothing about a cache)")
    Hf = um.summary(syn, cached_factor=1.0)
    check(Hf["cost_usd_cached_input_at_tenth"] == Hf["cost_usd"] and Hf["cached_input_rate_factor"] == 1.0,
          "H: --cached-input-factor 1.0 collapses the two tariffs (the factor is plumbed, not hard-wired)")
    Hp = um.summary(syn, in_price=1.0, out_price=1.0)
    check(Hp["prices_per_1M"] == {"in": 1.0, "out": 1.0} and abs(Hp["cost_usd"] - round(1_003_600 / 1e6 + 100_110 / 1e6, 4)) < 1e-9,
          "H: --in-price/--out-price together force one rate on every call ")

    tb = meter_out.count("Traceback")
    check(tb == 0, f"no handler tracebacks in the meter's stderr (got {tb})")
    print("\nRESULT:", "ALL PASS" if ok else "FAILURES ABOVE")
    print("log:", log)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
