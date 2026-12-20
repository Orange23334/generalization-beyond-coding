#!/usr/bin/env python3
"""An allowlisting proxy for runs of a purpose-built agent, and a log of everything they reached for.

WHY THE SOTA-AGENT SIDE NEEDS THIS AT ALL. The coding agent runs inside a container whose egress is
policed by Harbor's sidecar, derived from each benchmark's `web_mode`. A purpose-built agent run
from its own environment on the host has no container and no policy, so on a `web_mode: none`
benchmark the two sides of the comparison would be under opposite network rules: one sealed to the
model endpoint, the other on the open internet. Whichever way that asymmetry runs, it is not a
difference the benchmark is measuring. It is not hypothetical: agents with tool libraries reach
public databases and their authors' own services, and benchmarks whose gold answers are a public
dataset file make an open network a route to the answer key rather than to the answer.

WHAT IT DOES. A CONNECT proxy on localhost. Hosts on the allowlist are tunnelled; everything else
is refused with 403 and recorded. Every attempt, allowed or refused, is appended to a JSONL log
that `gates.py network` reads afterwards.

    # closed benchmark: the model endpoint and nothing else
    python egress_proxy.py --allow <model-endpoint-host> --log <run>/egress.jsonl &
    export HTTPS_PROXY=http://127.0.0.1:8899 HTTP_PROXY=http://127.0.0.1:8899
    ... run the agent ...

WHAT IT DOES NOT DO, stated plainly because a control believed to be airtight is worse than a
known-partial one. It works by the HTTP(S)_PROXY convention, which `requests`, `httpx`, `urllib`
and the `openai` client all honour. A library that opens a raw socket, hard-codes a proxy setting,
or resolves and connects itself is not covered. So a CLEAN log is evidence that nothing on the
proxy-respecting path went out; it is NOT proof that nothing went out. Treat a refusal as
conclusive and an empty log as suggestive, and where it matters put the run in a container with
the same sidecar the coding agent gets (harbor_sandbox.sh).

THE POLICY IS AN ARTIFACT, NOT A MEMORY OF THE COMMAND LINE. Callers redirect this program's
stdout to `<run>/proxy.out` and end the proxy with `kill`; stdout to a file is block-buffered and
SIGTERM's default disposition tears the process down without flushing, so a banner printed the
ordinary way never reaches the file. The deny half of the rule (what an allowlist leaves out, and
the `--deny` hosts of a run with leaking sites blocked) would then be provable only by re-reading
the launching script, never from the run. So the RESOLVED policy (each allow and deny entry with
its port pin, the client CIDRs, the bound addresses, which hosts are meter-only, and whether
loopback is exempt) is printed flushed AND appended as one JSON object to `egress.policy.jsonl`
beside the log, fsynced, before the listener takes its first connection. A resume appends a second object rather than overwriting
the first, so a policy that changed mid-run is visible instead of silently replaced.
`egress.jsonl` itself has one object per attempt.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import select
import signal
import socket
import socketserver
import sys
import threading
import time

_LOG_LOCK = threading.Lock()

# The three reasons a request is refused, and the exact X-Egress-Policy header each one sends.
# They live here rather than inline in the handler so the startup policy record can quote the
# strings a reader will actually see on the wire; a header and its documentation cannot drift.
REFUSAL = {
    "denied": "host on the deny list",
    "meter_only": "the backbone is reachable only through the meter",
    "not_allowed": "host not on the agent allowlist",
}

POLICY_LOG_NAME = "egress.policy.jsonl"


def _record(path, entry):
    if not path:
        return
    entry["t"] = time.time()
    with _LOG_LOCK:
        with open(path, "a") as fh:
            fh.write(json.dumps(entry) + "\n")


def _entry(spec):
    """Split one allow/deny entry into (host, port|None), exactly as _allowed matches it.

    `host:port` pins the entry to that one port; a bare `host` matches every port. This is the
    single parser for both the matcher and the startup policy banner, so what proxy.out claims is
    enforced is what `_allowed` enforces -- the two cannot drift.
    """
    spec = spec.lower().rstrip(".")
    host, _, port = spec.rpartition(":")
    if host and port.isdigit():
        return host, int(port)
    return spec, None


def _allowed(host, port, allow):
    """Exact host, or any subdomain of an allowed suffix, optionally pinned to ONE port.

    Suffix matching is on a DOT boundary. Plain `endswith` would let `evilhuggingface.co` through
    an allowlist naming `huggingface.co`, which is the standard way this check is got wrong.

    AN ENTRY MAY CARRY A PORT: `host:port` admits that port only, `host` admits every port. The
    port form exists because a bare loopback or bridge IP is not one service, it is every service
    the machine binds on 0.0.0.0: allowing 127.0.0.2 so that an agent can reach one embedding
    router at :8900 also leaves SSH, databases and web servers of the same machine answering
    through this proxy. The sidecar's own allowlist honours IP:PORT as well, so a run that needs a
    host-side service does not have to open the host.
    """
    host = host.lower().rstrip(".")
    for spec in allow:
        ah, ap = _entry(spec)
        if ap is not None and ap != port:
            continue
        if host == ah or host.endswith("." + ah):
            return True
    return False


class Handler(socketserver.StreamRequestHandler):
    allow_all = False
    timeout = 30
    allow: tuple = ()
    deny: tuple = ()      # checked before allow/allow_all; same dot-boundary suffix match
    client_nets: tuple = ()   # when set, only loopback and these networks may use the proxy
    # THE BACKBONE IS REACHABLE ONLY BY THE METER, AND THIS IS WHERE THAT IS ENFORCED.
    # probe.sh starts this proxy with --allow-from-env, which admits the host of the model endpoint,
    # and it has to: usage_meter.py dials the endpoint THROUGH this proxy. But every jailed container
    # also has HTTPS_PROXY pointing here, so without a further rule any client inside a jail could
    # CONNECT straight to the endpoint and make a model call that no meter counted, invisible to a
    # spend cap and to the reasoning-effort audit. The two callers are distinguishable without any
    # new plumbing: the meter connects from LOOPBACK, a container connects from the Docker bridge.
    # So a host on this list is admitted for loopback clients and refused for everyone else.
    loopback_only: tuple = ()
    logpath: str | None = None

    def handle(self):
        if self.client_nets:
            try:
                ip = ipaddress.ip_address(self.client_address[0])
                ok_client = ip.is_loopback or any(ip in n for n in self.client_nets)
            except ValueError:
                ok_client = False
            if not ok_client:
                _record(self.logpath, {"client": self.client_address[0], "refused_client": True})
                return
        try:
            line = self.rfile.readline(65536).decode("latin-1").strip()
        except Exception:
            return
        if not line:
            return
        parts = line.split()
        if len(parts) < 2:
            return
        method, target = parts[0], parts[1]

        if method.upper() == "CONNECT":
            host, _, port = target.partition(":")
            port = int(port or 443)
        else:
            # Plain HTTP through a proxy carries an absolute URI.
            rest = target.split("://", 1)[-1]
            hostport = rest.split("/", 1)[0]
            host, _, port = hostport.partition(":")
            port = int(port or 80)

        denied = _allowed(host, port, self.deny)
        ok = (not denied) and (self.allow_all or _allowed(host, port, self.allow))
        meter_only = False
        if ok and self.loopback_only and _allowed(host, port, self.loopback_only):
            try:
                meter_only = not ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                meter_only = True
            if meter_only:
                ok = False
        _record(self.logpath, {"host": host, "port": port, "method": method, "allowed": ok,
                               "client": self.client_address[0],
                               **({"denied": True} if denied else {}),
                               **({"meter_only": True} if meter_only else {})})
        if not ok:
            why = "denied" if denied else "meter_only" if meter_only else "not_allowed"
            self.wfile.write(b"HTTP/1.1 403 Forbidden\r\n"
                             b"Content-Length: 0\r\n"
                             + ("X-Egress-Policy: %s\r\n\r\n" % REFUSAL[why]).encode("latin-1"))
            return

        # Drain the rest of the request headers for CONNECT; for plain HTTP they are replayed.
        head = line + "\r\n"
        while True:
            try:
                h = self.rfile.readline(65536)
            except Exception:
                return
            if not h or h in (b"\r\n", b"\n"):
                head += "\r\n"
                break
            head += h.decode("latin-1")

        try:
            up = socket.create_connection((host, port), timeout=20)
        except Exception as e:
            _record(self.logpath, {"host": host, "port": port, "method": method,
                                   "allowed": True, "connect_error": type(e).__name__})
            self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            return

        if method.upper() == "CONNECT":
            self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self.wfile.flush()
        else:
            up.sendall(head.encode("latin-1"))

        self._pump(self.connection, up)

    # Idle limit on a tunnel. A limit of one minute silently cuts every call in which the model
    # endpoint stays quiet for a minute (a reasoning model producing a long answer does exactly
    # that), and the client then reports "Connection error" and retries into the same cut. A tunnel
    # that has gone quiet for half an hour is dead; one that has gone quiet for two minutes is
    # thinking.
    IDLE_TIMEOUT = 1800

    @classmethod
    def _pump(cls, a, b):
        socks = [a, b]
        try:
            while True:
                r, _, x = select.select(socks, [], socks, cls.IDLE_TIMEOUT)
                if x or not r:
                    break
                for s in r:
                    data = s.recv(65536)
                    if not data:
                        return
                    (b if s is a else a).sendall(data)
        except Exception:
            pass
        finally:
            for s in (a, b):
                try:
                    s.close()
                except Exception:
                    pass


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


# --------------------------------------------------------------------------------------------
# THE STARTUP POLICY ARTIFACT. Written once, before the first connection, because every caller
# ends this process with a signal (probe.sh traps EXIT and kills the recorded pid). SIGTERM's
# default disposition does not run atexit handlers and does not flush a block-buffered stdout, and
# SIGKILL cannot be caught at all, so anything deferred to shutdown is, in practice, never written.
# Startup + flush + fsync is the only shape that survives.
# --------------------------------------------------------------------------------------------

def _policy_record(a, listening, allow, deny, loopback_only, gateway, bind_error):
    """The policy as RESOLVED, not as typed: every entry split into host + port pin.

    `allow`, `deny` and `loopback_only` are the Handler's own tuples (lowercased, with the host of
    the model endpoint already appended), so the record describes what the handler matches, not argv.
    """
    def rows(specs):
        out = []
        for spec in specs:
            host, port = _entry(spec)
            out.append({"spec": spec, "host": host, "port": port,
                        "matches_subdomains": True,
                        "loopback_only": host in loopback_only})
        return out

    return {
        "event": "policy",
        "t": time.time(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
        "argv": list(sys.argv[1:]),
        "listen": list(listening),
        "port": int(listening[0].rsplit(":", 1)[1]) if listening else a.port,
        "bind_error": bind_error,
        "mode": "allow_all" if a.allow_all else "allowlist",
        "allow": rows(allow),
        "deny": rows(deny),
        "gateway_from_env": gateway,
        "loopback_only_hosts": sorted(loopback_only),
        # The NORMALISED networks the handler compares against, not the strings that were typed:
        # `--client-cidr 172.17.0.5/16` is enforced as 172.17.0.0/16 and must read as such.
        "client_cidrs": [str(c) for c in Handler.client_nets],
        # Handler.handle admits a loopback source address whatever --client-cidr says (the meter
        # dials the model endpoint through this proxy from 127.0.0.1); it is also the discriminator
        # that makes loopback_only_hosts enforceable at all.
        "loopback_client_exempt": True,
        "idle_timeout_s": a.idle_timeout,
        "log": os.path.abspath(a.log),
        "refusal_headers": dict(REFUSAL),
    }


def _fmt_entry(e):
    pin = "ALL PORTS" if e["port"] is None else "port %d ONLY" % e["port"]
    tail = "   [LOOPBACK CLIENTS ONLY -- the meter]" if e["loopback_only"] else ""
    return "      %-46s %-14s +subdomains (dot boundary)%s" % (e["spec"], pin, tail)


def _write_policy(policy_log, rec):
    """Append + fsync one JSON object. Returns None on success, else a reason string."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(policy_log)) or ".", exist_ok=True)
        with open(policy_log, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return None
    except Exception as e:
        return "%s: %s" % (type(e).__name__, e)


def _emit_policy(rec, policy_log, policy_err):
    out = ["",
           "  === EGRESS PROXY: RESOLVED POLICY (written before the first connection) ===",
           "  pid:        %d" % rec["pid"],
           "  started:    %s  (epoch %.3f)" % (rec["started_utc"], rec["t"]),
           "  listen:     %s" % (", ".join(rec["listen"]) or "(none)")]
    if rec["bind_error"]:
        out.append("  BIND FAILED: %s" % rec["bind_error"])
    if rec["client_cidrs"]:
        out.append("  clients:    loopback (ALWAYS exempt) + %s" % ", ".join(rec["client_cidrs"]))
    else:
        out.append("  clients:    loopback only -- no --client-cidr, and main() refuses a non-loopback "
                   "--bind without one, so nothing off this host can reach the listener at all")
    out.append("  mode:       " + ("ALLOW-ALL (open_web: refuse only the deny list, plus meter-only hosts "
                                   "to non-loopback clients; log everything)"
                                   if rec["mode"] == "allow_all"
                                   else "ALLOWLIST (refuse every host not listed below)"))
    out.append("  allow:")
    out.extend([_fmt_entry(e) for e in rec["allow"]] or ["      (none)"])
    out.append("  deny (checked FIRST -- overrides --allow and --allow-all):")
    out.extend([_fmt_entry(e) for e in rec["deny"]] or ["      (none)"])
    if rec["gateway_from_env"]:
        out.append("  gateway:    %s  (host of OPENAI_BASE_URL, added by --allow-from-env; reachable "
                   "from loopback only, i.e. the meter)" % rec["gateway_from_env"])
    out.append("  refusals:   " + "; ".join("%s -> 403 X-Egress-Policy: %s" % (k, v)
                                            for k, v in rec["refusal_headers"].items()))
    out.append("  idle:       %d s" % rec["idle_timeout_s"])
    out.append("  log:        %s   (one JSON object per attempt, allowed or refused)" % rec["log"])
    out.append("  policy:     %s%s" % (policy_log, "   [NOT WRITTEN: %s]" % policy_err if policy_err else ""))
    out.append("  export HTTPS_PROXY=http://127.0.0.1:%d HTTP_PROXY=http://127.0.0.1:%d"
               % (rec["port"], rec["port"]))
    out.append("  policy_json: " + json.dumps(rec, sort_keys=True))
    out.append("  === end policy ===")
    out.append("")
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


def _on_term(signum, _frame):
    # Nothing is deferred to here -- the policy is already on disk. This exists only so the run
    # artifact shows WHEN the proxy went away instead of stopping mid-file.
    print("  egress proxy stopped (signal %d)" % signum, flush=True)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow", action="append", default=[],
                    help="Host allowed through. Repeatable. A bare domain also admits its "
                         "subdomains, on a dot boundary. Append :PORT to pin an entry to one port "
                         "-- required for a host-side service, because a bare loopback or bridge "
                         "IP admits every port this machine binds on 0.0.0.0, not just yours.")
    ap.add_argument("--allow-all", action="store_true",
                    help="Refuse nothing, log everything: the mode for an open_web benchmark, where "
                         "the record of what was reached is the point and a refusal would change "
                         "the task.")
    ap.add_argument("--deny", action="append", default=[],
                    help="Host refused even under --allow-all (subdomains too, dot boundary): the "
                         "control of a run with the sites blocked that reproduce a benchmark's "
                         "answers. Logged as denied.")
    ap.add_argument("--allow-from-env", action="store_true",
                    help="Add the host of OPENAI_BASE_URL. The model endpoint has to be reachable "
                         "or the agent has no backbone, exactly as the coding agent's sidecar "
                         "admits its own model endpoint.")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--idle-timeout", type=int, default=1800,
                    help="seconds a tunnel may stay silent before it is closed (default 1800)")
    ap.add_argument("--log", required=True, help="JSONL log of every attempt, allowed or refused.")
    ap.add_argument("--bind", action="append", default=[],
                    help="Address to listen on. Repeatable. Default 127.0.0.1 only. A non-loopback address "
                         "(e.g. the Docker bridge's, so an agent's sandbox container can use the proxy) "
                         "requires --client-cidr, or the proxy would serve every container on the host.")
    ap.add_argument("--client-cidr", action="append", default=[],
                    help="Network allowed to use the proxy besides loopback. Repeatable.")
    ap.add_argument("--policy-log", default=None,
                    help="Where the RESOLVED policy is appended, one JSON object per proxy start. "
                         "Default: " + POLICY_LOG_NAME + " beside --log. Written and fsynced before "
                         "the listener takes a connection, because every caller ends this process "
                         "with a signal and nothing deferred to shutdown ever gets written.")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)   # stdout is a file in every caller
    except Exception:
        pass
    Handler.IDLE_TIMEOUT = a.idle_timeout

    allow = list(a.allow)
    loopback_only = []
    gw = None
    if a.allow_from_env:
        base = os.environ.get("OPENAI_BASE_URL", "")
        if base:
            gw = base.split("://", 1)[-1].split("/", 1)[0].split(":")[0]
            allow.append(gw)
            # The gateway is admitted for the METER and for nobody else. See Handler.loopback_only.
            loopback_only.append(gw)
    if not allow and not a.allow_all:
        print("  refusing to start with an empty allowlist: that is an open proxy, not a policy.",
              file=sys.stderr)
        return 2

    Handler.allow = tuple(h.lower() for h in allow)
    Handler.loopback_only = tuple(h.lower() for h in loopback_only)
    Handler.allow_all = bool(a.allow_all)
    Handler.deny = tuple(h.lower() for h in a.deny)
    Handler.logpath = a.log
    Handler.client_nets = tuple(ipaddress.ip_network(c, strict=False) for c in a.client_cidr)
    binds = a.bind or ["127.0.0.1"]
    if any(not ipaddress.ip_address(b).is_loopback for b in binds) and not a.client_cidr:
        print("  refusing a non-loopback --bind without --client-cidr.", file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(a.log)) or ".", exist_ok=True)
    policy_log = a.policy_log or os.path.join(
        os.path.dirname(os.path.abspath(a.log)) or ".", POLICY_LOG_NAME)

    # Bind first so the recorded addresses are the ones actually held, then record, then serve.
    # A bind failure still gets a policy artifact: "this is what would have been enforced, and it
    # never came up" is the thing a reader needs.
    bind_error, servers = None, []
    try:
        for b in binds:
            servers.append(Server((b, a.port), Handler))   # one at a time: a failed second
    except OSError as e:                                     # bind must not leak the first
        bind_error = "%s: %s" % (type(e).__name__, e)
    listening = ([f"{s.server_address[0]}:{s.server_address[1]}" for s in servers]
                 or [f"{b}:{a.port}" for b in binds])

    rec = _policy_record(a, listening, Handler.allow, Handler.deny, Handler.loopback_only, gw,
                         bind_error)
    policy_err = _write_policy(policy_log, rec)
    _emit_policy(rec, policy_log, policy_err)
    if policy_err:
        print("  WARNING: the resolved policy could not be written to %s (%s). The banner above is "
              "the only copy; gates.py cannot check the deny half from an artifact." % (policy_log, policy_err),
              file=sys.stderr, flush=True)
    if bind_error:
        for srv in servers:
            srv.server_close()
        return 2

    signal.signal(signal.SIGTERM, _on_term)
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
