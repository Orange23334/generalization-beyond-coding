#!/usr/bin/env python3
"""A byte pump with no policy of its own. It carries the agent's embedding requests from the sandbox
to the embedding service on the host, through the logging egress proxy. Used twice:

  --listen 127.0.0.2:P --target 127.0.0.1:8900                on the host: one address, one target
  --listen 127.0.0.1:8900 --target 127.0.0.2:P --proxy H:P    in the sandbox: out through the proxy's
                                                              CONNECT path, which carries a POST
                                                              body intact
"""
import argparse, socket, sys, threading


def pump(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d:
                break
            b.sendall(d)
    except Exception:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                s.close()
            except Exception:
                pass


def serve(c, target, proxy):
    try:
        first = proxy or target
        host, port = first.rsplit(":", 1)
        up = socket.create_connection((host, int(port)), timeout=20)
        if proxy:
            up.sendall(("CONNECT %s HTTP/1.1\r\nHost: %s\r\n\r\n" % (target, target)).encode())
            buf = b""
            while b"\r\n\r\n" not in buf:
                d = up.recv(4096)
                if not d:
                    raise OSError("proxy closed before the tunnel was established")
                buf += d
            if b" 200 " not in buf.split(b"\r\n")[0]:
                raise OSError("proxy refused: " + buf.split(b"\r\n")[0].decode("latin-1"))
            extra = buf.split(b"\r\n\r\n", 1)[1]
            if extra:
                c.sendall(extra)
        threading.Thread(target=pump, args=(c, up), daemon=True).start()
        pump(up, c)
    except Exception as e:
        print("relay error: %s: %s" % (type(e).__name__, e), flush=True)
        try:
            c.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--proxy", default=None)
    a = ap.parse_args()
    lh, lp = a.listen.rsplit(":", 1)
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((lh, int(lp)))
    srv.listen(64)
    print("relay %s -> %s%s" % (a.listen, a.target, " via " + a.proxy if a.proxy else ""), flush=True)
    sys.stdout.flush()
    while True:
        c, _ = srv.accept()
        threading.Thread(target=serve, args=(c, a.target, a.proxy), daemon=True).start()


main()
