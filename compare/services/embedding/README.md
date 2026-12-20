# Embedding service

Some purpose-built agents retrieve with a specific open-weight embedding model, and for them the
embedding model is part of the method: REMem (Test of Time) uses `nvidia/NV-Embed-v2`, RARG (BRIGHT)
builds its index with `nvidia/llama-nv-embed-reasoning-3b`. GSEM (MedAgentsBench) also runs on
`nvidia/NV-Embed-v2`, in place of the hosted model its shipped vectors come from (a deviation that
`sota_agents/gsem/recipe.yaml` declares).
This service hosts both models behind one OpenAI-compatible `/v1/embeddings` address, so an agent is
pointed at it by configuration. Each recipe states the embedding address and model it expects.

| file | what it does |
|---|---|
| `worker.py` | serves one model on one port (`/health`, `/v1/embeddings`); revisions are pinned in `MODELS`; vectors are returned as the model produces them (no normalisation, no truncation) |
| `router.py` | one address in front of the workers, routed by the request's `model` field; answers 503 when a worker is down instead of falling back to another model |
| `launch.sh` | starts both workers and the router |

## Setup

The two models need incompatible library versions, so each worker has its own virtual environment
under `EMBED_SERVICE_ROOT` (default `$COMPARE_WORK/services/embedding`):

```bash
ROOT=${EMBED_SERVICE_ROOT:-$COMPARE_WORK/services/embedding}
python3 -m venv $ROOT/venvs/nvembed2      # NV-Embed-v2: transformers 4.42.4, sentence-transformers 2.7.0
$ROOT/venvs/nvembed2/bin/pip install torch "transformers==4.42.4" "sentence-transformers==2.7.0" fastapi uvicorn pydantic
python3 -m venv $ROOT/.venv               # llama-nv-embed-reasoning-3b and the router: current libraries
$ROOT/.venv/bin/pip install torch transformers sentence-transformers fastapi uvicorn pydantic httpx
compare/services/embedding/launch.sh      # router on 127.0.0.1:8900, workers on 8901 and 8902
```

The weights are downloaded to `HF_HOME` (default `$COMPARE_WORK/services/hf_home`) on first start;
together the two models take about 22 GB of GPU memory in half precision. `ROUTER_PORT` changes the
router's port. The service listens on loopback only; the recipe of each agent that uses it says how its run
reaches it.

```bash
curl -s http://127.0.0.1:8900/v1/models
curl -s http://127.0.0.1:8900/v1/embeddings -H 'Content-Type: application/json' \
     -d '{"model": "nvidia/NV-Embed-v2", "input": ["hello"]}' | head -c 200
```
