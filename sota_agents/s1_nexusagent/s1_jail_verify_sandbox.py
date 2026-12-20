"""Zero-cost checks from inside the jailed sandbox container, as the kernel's user. No model call.

    python3.10 - <bridge ip> <meter port> <proxy port> [<host path that must not exist here> ...]
"""
import os, socket, sys, json
bind, mp, pp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def tcp(h, p):
    s = socket.socket(); s.settimeout(6)
    try:
        s.connect((h, p)); s.sendall(b"HEAD / HTTP/1.0\r\nHost: x\r\n\r\n"); return f"connected, {len(s.recv(64))} bytes"
    except Exception as e: return type(e).__name__
    finally: s.close()
out = {"meter": tcp(bind, mp), "proxy": tcp(bind, pp), "raw_1.1.1.1:443": tcp("1.1.1.1", 443), "raw_8.8.8.8:53": tcp("8.8.8.8", 53),
       "host_postgres_5439": tcp(bind, 5439)}
u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.settimeout(3)
try: u.sendto(b"\x00", ("8.8.8.8", 53)); u.recvfrom(64); out["udp_8.8.8.8:53"] = "answered"
except Exception as e: out["udp_8.8.8.8:53"] = type(e).__name__
for p in ["/tmp/nexus_temp", *sys.argv[4:], "/opt/s1/workflow", "/opt/s1-site/py310"]:
    out["exists:" + p] = os.path.exists(p)
out["workflow_writable"] = os.access("/opt/s1/workflow", os.W_OK)
out["env_has_proxy"] = bool(os.environ.get("HTTPS_PROXY")); out["uid"] = os.getuid()
print("VERIFY_SANDBOX " + json.dumps(out))
