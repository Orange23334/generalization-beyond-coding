"""Check that the memory's embedding cache was rebuilt with the 4,096-d embedding model.

    check_embedding_cache.py <clone>

GSEM ships `src/phase3/retrieval/data/embeddings.jsonl` with 1,024-d vectors of a hosted embedding
model. The dense scorer returns cosine 0.0 for vectors of different length, so a query embedded
with another model silently switches the dense channel off. The cache must therefore hold one
4,096-d vector (nvidia/NV-Embed-v2) for every experience of `experience.jsonl`.
"""
import json
import sys
from pathlib import Path

data = Path(sys.argv[1]) / "src" / "phase3" / "retrieval" / "data"
exp_ids = set()
for line in (data / "experience.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        exp_ids.add(row.get("id") or row.get("exp_id"))
dims, cached = {}, set()
with (data / "embeddings.jsonl").open(encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            d = json.loads(line)
            cached.add(d.get("exp_id"))
            dims[len(d.get("embedding") or [])] = dims.get(len(d.get("embedding") or []), 0) + 1
if set(dims) != {4096}:
    sys.exit(f"embeddings.jsonl holds vectors of length {dims}; rebuild it with nvidia/NV-Embed-v2 (NOTES.md)")
missing = exp_ids - cached
if missing:
    sys.exit(f"{len(missing)} of {len(exp_ids)} experiences have no cached vector; rebuild the cache (NOTES.md)")
print(f"[cache] {len(cached)} vectors, 4096-d, cover all {len(exp_ids)} experiences")
