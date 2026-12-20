"""Zero-cost checks from inside the jailed runner container (run.sh --verify-only). No model call.

Prints one line, VERIFY_RUNNER {...}: what the runner can reach (sandbox API, meter, a raw outside address,
two other ports of the host, two hosts through the proxy, DNS), which host paths it can see, and whether the
agent's graph imports. S1_VERIFY_HIDDEN_PATHS (colon-separated) names host paths that must NOT be visible.
"""
import os, socket, sys, json, urllib.request
out = {}
def tcp(h, p, send=b"HEAD / HTTP/1.0\r\nHost: x\r\n\r\n"):
    s = socket.socket(); s.settimeout(6)
    try:
        s.connect((h, p)); s.sendall(send); d = s.recv(64); return f"connected, {len(d)} bytes"
    except Exception as e: return type(e).__name__
    finally: s.close()
bind = os.environ["SANDBOX_METER_URL"].split("//")[1].split(":")[0]
mp = int(os.environ["SANDBOX_METER_URL"].rsplit(":", 1)[1]); pp = int(os.environ["SANDBOX_PROXY_URL"].rsplit(":", 1)[1])
out["sandbox_api_127.0.0.1:8080"] = tcp("127.0.0.1", 8080, b"GET /v1/sandbox HTTP/1.0\r\n\r\n")
out["meter"] = tcp(bind, mp)
out["raw_1.1.1.1:443"] = tcp("1.1.1.1", 443)
out["host_postgres_5439"] = tcp(bind, 5439)
out["host_9001"] = tcp(bind, 9001)
def connect_via_proxy(host):
    s = socket.socket(); s.settimeout(8)
    try:
        s.connect((bind, pp)); s.sendall(f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n".encode())
        return s.recv(64).split(b"\r\n")[0].decode(errors="replace")
    except Exception as e: return type(e).__name__
    finally: s.close()
out["proxy_CONNECT_huggingface.co"] = connect_via_proxy("huggingface.co")
out["proxy_CONNECT_pubchem.ncbi.nlm.nih.gov"] = connect_via_proxy("pubchem.ncbi.nlm.nih.gov")
try: socket.getaddrinfo("huggingface.co", 443); out["dns"] = "resolves"
except Exception as e: out["dns"] = type(e).__name__
for p in [x for x in os.environ.get("S1_VERIFY_HIDDEN_PATHS", "").split(":") if x] + ["/tmp/nexus_temp"]:
    out["visible:" + p] = os.path.exists(p)
log = os.path.join(os.getcwd(), "nexus_agent.log")
out["nexus_agent.log_bytes_in_jail"] = os.path.getsize(log)
out["checkout_writable"] = os.access(os.path.join(os.getcwd(), "README.md"), os.W_OK)
q = [json.loads(l) for l in open(os.environ["PROBE_DIR"] + "/questions.nogold.jsonl")]
out["questions_keys"] = sorted({k for r in q for k in r})
try:
    sys.path.insert(0, "."); import workflow.graph  # import only: builds clients, sends nothing
    out["s1_graph_import"] = "ok"
except Exception as e: out["s1_graph_import"] = f"{type(e).__name__}: {str(e)[:160]}"
print("VERIFY_RUNNER " + json.dumps(out))
