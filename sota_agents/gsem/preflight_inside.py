"""Where the agent runs: prove the embedding endpoint is reachable before any model call.

GSEM's `_embed_one` swallows every exception and returns [], which scores the dense channel 0 for
every experience and still produces answers. So an unreachable embedding service must stop the run
here instead of degrading it quietly. Under the sandbox this is also the end-to-end test of the
relay: the request travels sandbox relay -> CONNECT -> egress proxy -> host relay -> service, with
GSEM's own openai client.
"""
import os, sys
from openai import OpenAI

base, key = os.environ.get("OPENAI_BASE_URL"), os.environ.get("OPENAI_API_KEY")
if not base or not key:
    print("preflight: OPENAI_BASE_URL / OPENAI_API_KEY empty where the agent runs", file=sys.stderr); sys.exit(3)
if "127.0.0.1" not in os.environ.get("NO_PROXY", ""):
    print(f"preflight: NO_PROXY={os.environ.get('NO_PROXY')!r} does not cover 127.0.0.1, so the embedding "
          f"call would be handed to the egress proxy as plain HTTP and lose body bytes", file=sys.stderr); sys.exit(3)
emb = OpenAI(api_key=os.environ.get("EMBEDDING_API_KEY", "dummy"), base_url=os.environ["EMBEDDING_BASE_URL"])
try:
    v = emb.embeddings.create(model=os.environ["EMBEDDING_MODEL"], input="readiness check").data[0].embedding
except Exception as exc:                                  # noqa: BLE001
    print(f"preflight: embedding endpoint {os.environ['EMBEDDING_BASE_URL']} unreachable from where the agent runs: "
          f"{type(exc).__name__}: {exc}", file=sys.stderr)
    print("preflight: refusing to run -- FindStartTwoStage would score the dense channel 0 in silence", file=sys.stderr)
    sys.exit(3)
if len(v) != 4096:
    print(f"preflight: embedding is {len(v)}-d, expected 4096 (a length mismatch makes every cosine 0.0)", file=sys.stderr); sys.exit(3)
print(f"preflight: embeddings OK ({len(v)}-d) via {os.environ['EMBEDDING_BASE_URL']}; meter base {base}", flush=True)
