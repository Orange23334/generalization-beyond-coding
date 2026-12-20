"""Check that the embedding service on the host serves nvidia/NV-Embed-v2 with 4,096-d vectors.

    check_embedding_service.py <host:port>

`GET /v1/models` does no GPU work. The memory cache of this recipe is 4,096-d; a query vector of
another length makes every cosine 0.0 without any error.
"""
import json, sys, urllib.request
hp = sys.argv[1]
o = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    served = json.load(o.open(f"http://{hp}/v1/models", timeout=10))
except Exception as e:
    print(f"  the embedding router at {hp} is not answering ({type(e).__name__}: {e}).")
    print("  Start the embedding service first (compare/services)."); sys.exit(1)
m = {d.get("id"): d for d in served.get("data", [])}
if "nvidia/NV-Embed-v2" not in m:
    print(f"  the router at {hp} serves {sorted(m)}, not nvidia/NV-Embed-v2"); sys.exit(1)
dim = m["nvidia/NV-Embed-v2"].get("dim")
if dim != 4096:
    print(f"  the router reports dim={dim}; the rebuilt memory cache is 4,096-d and a length"
          f" mismatch makes every cosine 0.0 in silence"); sys.exit(1)
print(f"[route] router {hp} serves nvidia/NV-Embed-v2, dim {dim}, status {m['nvidia/NV-Embed-v2'].get('status')}")
