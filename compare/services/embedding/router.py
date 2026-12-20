#!/usr/bin/env python3
"""One base_url in front of the per-model embedding workers, so an agent points here by config.

Agents that embed already speak the OpenAI shape (they construct `OpenAI(base_url=...)`, read
OPENAI_BASE_URL, or take an embedding base_url from their config), so serving that shape means an
agent is redirected by an environment variable instead of by a patch. That is the smallest
intervention available, and it matters: every patch to an agent is a way its number could stop
meaning what the paper's number means.

Routing is by the `model` field, exactly as the OpenAI API does it. A worker is a separate process
because the two models cannot share a Python environment; see worker.py.

    python router.py --worker nvidia/NV-Embed-v2=8901 \
                     --worker nvidia/llama-nv-embed-reasoning-3b=8902 --port 8900

FAILS LOUDLY WHEN A WORKER IS DOWN. A router that quietly fell back to another model would hand an
agent a different embedding space than the one it asked for, and the resulting score would look
ordinary. An unreachable worker is a 503 naming the model and its port.
"""
from __future__ import annotations

import argparse
import sys

import httpx
from fastapi import FastAPI, HTTPException, Request


def build_app(routes: dict[str, str]):
    app = FastAPI(title="embedding router")

    @app.get("/v1/models")
    async def list_models():
        out = []
        async with httpx.AsyncClient(timeout=5) as c:
            for name, base in routes.items():
                entry = {"id": name, "object": "model", "owned_by": "self-hosted",
                         "base": base, "status": "unreachable"}
                try:
                    r = await c.get(f"{base}/health")
                    if r.status_code == 200:
                        entry.update(r.json(), status="ok")
                except Exception:
                    pass
                out.append(entry)
        return {"object": "list", "data": out}

    @app.post("/v1/embeddings")
    async def embeddings(req: Request):
        body = await req.json()
        name = body.get("model")
        if name not in routes:
            raise HTTPException(404, f"unknown model {name!r}; served: {sorted(routes)}")
        # No timeout on the request itself: a full corpus index build sends large batches and a
        # router-side cutoff would truncate an index rather than fail it, which is worse.
        async with httpx.AsyncClient(timeout=None) as c:
            try:
                r = await c.post(f"{routes[name]}/v1/embeddings", json=body)
            except Exception as e:
                raise HTTPException(503, f"worker for {name} at {routes[name]} is unreachable "
                                         f"({type(e).__name__}); start it with worker.py")
        if r.status_code != 200:
            raise HTTPException(r.status_code, r.text[:500])
        return r.json()

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worker", action="append", required=True, metavar="MODEL=PORT",
                    help="Repeatable. e.g. --worker nvidia/NV-Embed-v2=8901")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8900)
    a = ap.parse_args()

    routes = {}
    for w in a.worker:
        if "=" not in w:
            print(f"  --worker wants MODEL=PORT, got {w!r}", file=sys.stderr)
            return 2
        name, port = w.rsplit("=", 1)
        routes[name] = f"http://127.0.0.1:{int(port)}"

    print(f"  router on {a.host}:{a.port}")
    for n, b in routes.items():
        print(f"    {n} -> {b}")
    import uvicorn
    uvicorn.run(build_app(routes), host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
