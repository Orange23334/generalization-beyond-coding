#!/usr/bin/env python3
"""Serve ONE embedding model of a purpose-built agent over an OpenAI-compatible /v1/embeddings.

ONE MODEL PER PROCESS, BECAUSE THE TWO CANNOT SHARE ONE. NV-Embed-v2's remote code predates the
current transformers API (under transformers 5.x it dies with `'NVEmbedModel' object has no
attribute 'all_tied_weights_keys'`) and needs transformers 4.42.4 with sentence-transformers 2.7.0,
whose SentenceTransformer has no `model_kwargs` argument at all. llama-nv-embed-reasoning-3b runs on
the current libraries and is loaded with `model_kwargs`. So the two differ in library version AND in
the code that loads them, and no single environment satisfies both. Each gets its own virtual
environment, its own process, and a port; `router.py` puts one base_url in front.

WHY SELF-HOST AT ALL. For these two the embedding IS the method: REMem's published Test of Time
result is "REMem-I ... with NV-Embed-v2 retrieval", and RARG builds its BRIGHT FAISS index with
llama-nv-embed-reasoning-3b. Substituting either would change what is measured, and on a retrieval
benchmark it would change it profoundly. Both are open weights, so hosting them on one GPU
reproduces the published setting.

    python worker.py --model nvidia/NV-Embed-v2 --port 8901

NORMALISATION IS NEVER APPLIED. NV-Embed-v2 returns unit vectors (L2 norm 1.000, 4096 dimensions)
and llama-nv-embed-reasoning-3b does not (L2 norm about 67, 3072 dimensions). Forcing either
convention would silently rewrite one model's output, and code that treats a dot product as cosine
similarity would then rank differently without erroring. Each model's own convention is passed
through unchanged; a caller that needs unit vectors normalises for itself.
"""
from __future__ import annotations

import argparse
import logging
import os
import time

from pydantic import BaseModel

logger = logging.getLogger("embedding-worker")

# Hugging Face repository -> pinned revision, the environment it needs (relative to the service
# root, see launch.sh), and how it must be loaded. Neither model is gated.
MODELS = {
    "nvidia/NV-Embed-v2": {
        "revision": "3fa59658547d",
        "venv": "venvs/nvembed2",
        "load": "half",          # sentence-transformers 2.7.0 has no model_kwargs
        "dim": 4096,
        "normalized": True,
        "vram_gb": 15.7,
        "used_by": "REMem on test_of_time (the published result names it)",
    },
    "nvidia/llama-nv-embed-reasoning-3b": {
        "revision": "4234447befe1",
        "venv": ".venv",
        "load": "model_kwargs",
        "dim": 3072,
        "normalized": False,
        "vram_gb": 6.4,
        "used_by": "RARG on bright (its index build script)",
    },
}


def load(name: str):
    import torch
    from sentence_transformers import SentenceTransformer

    spec = MODELS[name]
    t0 = time.time()
    if spec["load"] == "model_kwargs":
        m = SentenceTransformer(name, revision=spec["revision"], trust_remote_code=True,
                                device="cuda", model_kwargs={"torch_dtype": torch.float16})
    else:
        m = SentenceTransformer(name, revision=spec["revision"], trust_remote_code=True,
                                device="cuda").half()
    logger.info("loaded %s @ %s in %.1fs", name, spec["revision"], time.time() - t0)
    return m


# MODULE SCOPE, DELIBERATELY. With `from __future__ import annotations` at the top of this file
# every annotation is a STRING that FastAPI resolves with get_type_hints against the function's
# MODULE globals. A class defined inside build_app is not there, resolution fails, and FastAPI
# silently falls back to treating the parameter as a QUERY parameter, so every POST /v1/embeddings
# returns
#   422 {"type":"missing","loc":["query","req"]}
# while GET /health and GET /v1/models keep answering normally. A health endpoint that does not
# exercise the request path proves the process is alive and nothing else.
class Req(BaseModel):
    input: str | list[str]
    model: str | None = None
    encoding_format: str | None = "float"
    dimensions: int | None = None


def build_app(name: str, model):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    spec = MODELS[name]

    app = FastAPI(title=f"embedding worker: {name}")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": name, "revision": spec["revision"],
                "dim": spec["dim"], "normalized": spec["normalized"]}

    @app.post("/v1/embeddings")
    def embeddings(req: Req):
        if req.model and req.model != name:
            raise HTTPException(404, f"this worker serves {name!r}, not {req.model!r}")
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        if not texts:
            raise HTTPException(400, "input is empty")
        t0 = time.time()
        vecs = model.encode(texts, show_progress_bar=False)
        logger.info("%d text(s) in %.2fs", len(texts), time.time() - t0)
        # OpenAI's `dimensions` is Matryoshka truncation. Refused rather than honoured: neither
        # model is trained for it, and a quietly shortened vector changes retrieval quality in a
        # way that would surface later as an unexplained score.
        if req.dimensions is not None and req.dimensions != len(vecs[0]):
            raise HTTPException(400, f"{name} emits {len(vecs[0])} dimensions and is not "
                                     f"Matryoshka-trained; refusing to truncate")
        return {
            "object": "list", "model": name,
            "data": [{"object": "embedding", "index": i, "embedding": v.tolist()}
                     for i, v in enumerate(vecs)],
            # Zero, not a guess: nothing here bills by token, and a fabricated count would be
            # read as real by a cost gate.
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not os.environ.get("HF_HOME"):
        logger.warning("HF_HOME unset; weights go to the default Hugging Face cache in the home "
                       "folder. Set HF_HOME to a disk with room for them (launch.sh does).")
    import uvicorn
    uvicorn.run(build_app(a.model, load(a.model)), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
