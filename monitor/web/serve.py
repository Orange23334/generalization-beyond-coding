#!/usr/bin/env python3
"""Serve the review page and keep the comments and stars people leave on it.

A static file cannot hold a note, so a reader who spots a wrong verdict on a page that is only a
file has nowhere to put it. This serves the built page and adds the comment and star endpoints.
Comments live in one JSON file and stars in another, so they survive a restart and there is no
database to run.

    GET  /api/comments            every comment, for the page to render
    POST /api/comments            leave one
    POST /api/comments/resolve    mark one handled
    GET  /api/stars               the shortlist: which benchmarks and methods are starred
    POST /api/stars               replace it

A comment is anchored by IDENTITY, never by position. The page numbers its rows `g0r3` at render
time, so a re-audit that adds one row above moves every id below it -- and a comment keyed that way
would silently end up on somebody else's number. Benchmark name plus method name plus the paper the
row came from does not move.

The score is NOT part of that key, though it is the obvious third component. A row comment is
usually "this number is wrong", and keying on the number means the comment detaches the moment
somebody fixes it -- the one moment it needs to still be there, so the person who raised it can see
it was handled.

    python3 monitor/web/serve.py --port 8777

By default it serves monitor/web/build/monitor.html (run build.py first) and keeps comments and
stars in monitor/data/comments.json and monitor/data/stars.json; --page, --comments and --stars
point it elsewhere. A store that does not exist is created empty when the server starts; a store
that exists but cannot be read is never overwritten. --prefix names the path prefix the page is
published under when a reverse proxy sits in front of the server.
"""
import json, os, re, sys, time, threading, argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "build" / "monitor.html"
STORE = ROOT.parent / "data" / "comments.json"
# The path prefix a reverse proxy publishes the page under ("/review"), or "" for none.
PREFIX = ""
_lock = threading.Lock()

MAX_BODY = 64 * 1024
MAX_TEXT = 4000
# Benchmark names run to 425 characters and row keys to 541. The page matches comments and stars on
# the whole name, so a cap below that would detach them; these leave room.
MAX_NAME = 1000
MAX_ROW = 2000
# This has no authentication, and behind a public proxy that means anyone who finds the URL can
# write to the file. The caps are what stands between a comment box and a full disk.
MAX_COMMENTS = 5000
RATE_PER_MIN = 20
_recent = {}


class StoreError(Exception):
    pass


def read_store(path, kind):
    """The parsed store; an empty one when the file does not exist yet. A file that exists but
    cannot be read raises StoreError instead: answering with an empty store would let the next
    write replace every comment in it, after a hand edit that left a stray comma, for example."""
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
    except FileNotFoundError:
        return kind()
    except (OSError, ValueError) as e:
        raise StoreError(f"{path}: {e}")
    if not isinstance(d, kind):
        raise StoreError(f"{path}: not a JSON {'list' if kind is list else 'object'}")
    return d


def write_store(path, obj):
    # Write beside the target and rename, so a crash mid-write cannot leave a half file. The folder
    # is made on the way: a store path given by an option may not exist yet.
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def create_if_missing(path, kind):
    """Create an empty store where there is none. A path that exists is left alone, readable or
    not: only a write that follows a successful read may replace a store."""
    if not os.path.lexists(path):
        write_store(path, kind())


def load():
    return read_store(STORE, list)


def save(rows):
    write_store(STORE, rows)


# ---- stars ----------------------------------------------------------------
# The page keeps stars in the browser's localStorage: per browser, per origin. On their own that
# makes the one thing on the page that cannot be recomputed -- a person's judgement about which
# benchmarks are worth a run -- the only thing a cleared cache or a second machine would destroy.
# The server copy is what makes the shortlist durable and shared.
#
# Their own file, not folded into the comments: a comment is a message with an author and a
# thread, a star is set membership, and sharing a store would make every star toggle rewrite the
# comment file.
STARS = ROOT.parent / "data" / "stars.json"
MAX_STARS = 4000


def load_stars():
    return read_store(STARS, dict)


def save_stars(d):
    write_store(STARS, d)


def clean(s, cap=MAX_TEXT):
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(s or ""))[:cap].strip()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(PAGE.parent), **kw)

    # An allowlist of one file: whatever else sits in the page's folder, the server answers with
    # the built page and the two API endpoints only. Serving a folder as static files publishes
    # everything in it, and a working folder can hold credentials and records that were never
    # meant to leave the machine.
    def send_head(self):
        p = urlparse(self.path).path
        name = unquote(p.rstrip("/").rsplit("/", 1)[-1])
        # The page answers at the root, at the prefix (whether or not the proxy strips it before
        # the request arrives), and under the names index.html and its own file name.
        if (PREFIX and p.rstrip("/").endswith(PREFIX)) or p.rstrip("/") == "" or name == "index.html":
            name = PAGE.name
        if name != PAGE.name:
            self.send_error(404, "not found")
            return None
        self.path = "/" + quote(name)
        return super().send_head()

    def list_directory(self, path):
        self.send_error(403, "no directory listing")
        return None

    def log_message(self, fmt, *args):
        if "/api/" in (self.path or ""):
            sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        # Behind a reverse proxy this is mounted under a prefix, and whether the prefix is stripped
        # before it reaches us is the proxy's business, not ours. Match on the tail so both shapes
        # work.
        try:
            if path.rstrip("/").endswith("/api/comments") or path == "/api/comments":
                with _lock:
                    return self._json({"comments": load()})
            if path.rstrip("/").endswith("/api/stars"):
                with _lock:
                    return self._json(load_stars() or {"benchmarks": [], "methods": [], "at": None})
        except StoreError as e:
            return self._store_error(e)
        return super().do_GET()

    def _store_error(self, e):
        sys.stderr.write(f"store unreadable, nothing written: {e}\n")
        return self._json({"error": "the server's store cannot be read; nothing was saved"}, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        if "/api/comments" not in path and "/api/stars" not in path:
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._json({"error": "too large"}, 413)
            if n < 0:       # read(-1) would read to the end of the stream, past the cap above
                return self._json({"error": "bad request: negative Content-Length"}, 400)
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            return self._json({"error": f"bad request: {type(e).__name__}"}, 400)

        try:
            return self._post(path, payload)
        except StoreError as e:
            return self._store_error(e)

    def _post(self, path, payload):
        if path.rstrip("/").endswith("/api/stars"):
            with _lock:
                load_stars()                # refuse to replace a store that cannot be read
                b = [clean(x, MAX_NAME) for x in (payload.get("benchmarks") or [])][:MAX_STARS]
                m = [clean(x, MAX_NAME) for x in (payload.get("methods") or [])][:MAX_STARS]
                # The whole set every time, not a diff. A toggle is "this is what I have now",
                # and a server that had to reconstruct the set from adds and removes would get it
                # wrong the first time two tabs were open.
                # [benchmark, "ready"|"pending"] pairs: where the reviewer has overruled the
                # automatic column split. Same kind of state as a star -- a judgement, not a
                # derivation -- so it travels with them.
                mv = [[clean(k, MAX_NAME), clean(v, 16)] for k, v in (payload.get("moved") or [])
                      if clean(k, MAX_NAME) and clean(v, 16) in ("ready", "pending")][:MAX_STARS]
                save_stars({"benchmarks": sorted(set(filter(None, b))),
                            "methods": sorted(set(filter(None, m))),
                            "moved": mv,
                            "at": time.strftime("%Y-%m-%d %H:%M"),
                            "by": clean(payload.get("author"), 60) or None})
                return self._json({"ok": True, "n_benchmarks": len(set(b)), "n_methods": len(set(m))})

        with _lock:
            rows = load()
            if path.rstrip("/").endswith("/resolve"):
                cid = str(payload.get("id") or "")
                hit = next((c for c in rows if c.get("id") == cid), None)
                if not hit:
                    return self._json({"error": "no such comment"}, 404)
                hit["resolved"] = bool(payload.get("resolved", True))
                hit["resolved_by"] = clean(payload.get("author"), 60)
                save(rows)
                return self._json({"ok": True, "comment": hit})

            text = clean(payload.get("text"))
            if not text:
                return self._json({"error": "empty comment"}, 400)
            if len(rows) >= MAX_COMMENTS:
                return self._json({"error": "comment limit reached"}, 429)
            ip, now = self.address_string(), time.time()
            _recent[ip] = [t for t in _recent.get(ip, []) if now - t < 60]
            if len(_recent[ip]) >= RATE_PER_MIN:
                return self._json({"error": "too many comments; slow down"}, 429)
            _recent[ip].append(now)
            c = {
                "id": f"c{int(time.time()*1000)}{len(rows)}",
                "at": time.strftime("%Y-%m-%d %H:%M"),
                "author": clean(payload.get("author"), 60) or "anonymous",
                "kind": clean(payload.get("kind"), 20) or "note",
                "text": text,
                # Identity, not position. A re-audit renumbers every row on the page.
                "benchmark": clean(payload.get("benchmark"), MAX_NAME) or None,
                # Which ROW, when the note is about one. Composed by the page from the benchmark,
                # the method name and the paper it came from -- never the rendered `g0r3` id, and
                # deliberately not the score: a comment that says "this number is wrong" has to
                # survive the number being corrected, or it vanishes at the moment it is acted on.
                "row": clean(payload.get("row"), MAX_ROW) or None,
                # A reply hangs off the comment it answers. Threading by parent id rather than by
                # timestamp order, so a reply stays attached when other comments arrive between.
                "parent": clean(payload.get("parent"), 40) or None,
                "resolved": False,
            }
            rows.append(c)
            save(rows)
            return self._json({"ok": True, "comment": c})


def main():
    global PAGE, STORE, STARS, PREFIX
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8777)
    # Default stays on loopback. Anyone remote should reach it over an SSH tunnel or a reverse
    # proxy rather than by opening a port that has no authentication in front of it.
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--page", type=Path, default=PAGE, help="the built page (default: monitor/web/build/monitor.html)")
    ap.add_argument("--comments", type=Path, default=STORE, help="comment store (default: monitor/data/comments.json)")
    ap.add_argument("--stars", type=Path, default=STARS, help="star store (default: monitor/data/stars.json)")
    ap.add_argument("--prefix", default="",
                    help="path prefix the page is published under behind a reverse proxy, for example /review")
    a = ap.parse_args()
    # absolute(), not resolve(): a page reached through a symlink keeps the link's name, and the file
    # is opened by that name on every request, so a rebuilt target is served at once.
    PAGE, STORE, STARS = a.page.absolute(), a.comments.absolute(), a.stars.absolute()
    PREFIX = "/" + a.prefix.strip("/") if a.prefix.strip("/") else ""
    if not PAGE.is_file():
        raise SystemExit(f"no page at {PAGE}; run build.py first")
    for path, kind in ((STORE, list), (STARS, dict)):
        try:
            create_if_missing(path, kind)
        except OSError as e:
            print(f"cannot create the store {path} ({e}); writes to it will fail", file=sys.stderr, flush=True)
    try:
        held = f"{len(load())} comments in {STORE}"
    except StoreError as e:
        held = f"COMMENT STORE UNREADABLE, comments are refused until it is fixed: {e}"
    print(f"serving {PAGE} on http://{a.bind}:{a.port}{PREFIX or ''}/  ({held})", flush=True)
    ThreadingHTTPServer((a.bind, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
