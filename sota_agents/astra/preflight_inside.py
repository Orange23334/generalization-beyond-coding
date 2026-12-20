"""Checks made where the agent runs, before the first model call. Refuses rather than degrading.

Six things, each of which changes what a run measures without failing it:
  1. the three variables that switch path retrieval to an embedding endpoint are unset here;
  2. the embedding is the local path, so TreeQA takes the local branch
     (treeqa.py: `embedding_api_mode = bool(embedding_model_name)`);
  3. the Multilingual-E5-Large snapshot loads offline and returns 1024 dimensions, because an
     embedding failure inside TreeQA is not loud;
  4. OPENAI_BASE_URL and OPENAI_API_KEY are set (the usage meter of this run);
  5. the dataset given to the agent carries no labels;
  6. no file with labels is visible from here (ASTRA_PREFLIGHT_FORBIDDEN, a colon-separated list
     of paths that must not exist: the dataset source and the clone's own dataset copy).
"""
import json, os, sys

fail = []
for v in ("ASTRA_EMBEDDING_MODEL_NAME", "ASTRA_EMBEDDING_BASE_URL", "ASTRA_EMBEDDING_API_KEY"):
    if os.environ.get(v):
        fail.append(f"{v} is set where the agent runs: treeqa.py would reroute path retrieval to an embedding endpoint")
path = os.environ.get("ASTRA_EMBEDDING_MODEL_PATH", "")
if not path or not os.path.isdir(path):
    fail.append(f"ASTRA_EMBEDDING_MODEL_PATH={path!r} is not a directory in here")
base = os.environ.get("OPENAI_BASE_URL", "")
if not base:
    fail.append(f"OPENAI_BASE_URL is not set: {base or '<unset>'}")
if not os.environ.get("OPENAI_API_KEY"):
    fail.append("OPENAI_API_KEY is empty where the agent runs")
if os.environ.get("ASTRA_TIMEOUT_MS") != "600000":
    fail.append(f"ASTRA_TIMEOUT_MS={os.environ.get('ASTRA_TIMEOUT_MS')!r}, not 600000")
if os.environ.get("HF_HUB_OFFLINE") != "1":
    fail.append("HF_HUB_OFFLINE is not 1; the first SentenceTransformer call would reach for huggingface.co")
ds = os.path.join(os.environ.get("ASTRA_DATASET_DIR", ""), os.environ.get("ASTRA_SSTQA_SPLIT", ""))
try:
    rows = [json.loads(l) for l in open(os.path.join(ds, "test.jsonl"), encoding="utf-8") if l.strip()]
    withgold = [r["id"] for r in rows if str(r.get("label") or "").strip()]
    if withgold:
        fail.append(f"the dataset given to the agent carries gold on {len(withgold)} rows")
    if len(rows) != 764:
        fail.append(f"the dataset given to the agent has {len(rows)} rows, expected 764")
    ntab = len([f for f in os.listdir(os.path.join(ds, "table")) if f.endswith(".xlsx")])
    if ntab != 102:
        fail.append(f"{ntab} workbooks are mounted, expected 102")
except Exception as exc:                                       # noqa: BLE001
    fail.append(f"cannot read the dataset at {ds}: {type(exc).__name__}: {exc}")
for p in [x for x in os.environ.get("ASTRA_PREFLIGHT_FORBIDDEN", "").split(":") if x]:
    if os.path.exists(p):
        fail.append(f"gold material is visible where the agent runs: {p}")
if fail:
    print("[preflight] REFUSING:")
    for f in fail:
        print("  -", f)
    sys.exit(3)
try:
    import sentence_transformers
    m = sentence_transformers.SentenceTransformer(path)
    v = m.encode("测试：树形表格路径检索")
    if len(v) != 1024:
        print(f"[preflight] REFUSING: the embedding model returned {len(v)} dims, not 1024", file=sys.stderr)
        sys.exit(3)
except Exception as exc:                                       # noqa: BLE001
    print(f"[preflight] REFUSING: the E5 snapshot did not load offline: "
          f"{type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(3)
print(f"[preflight] ok: local E5 at {path} loads offline (1024-d), the three embedding-endpoint "
      f"variables are unset, the dataset carries no labels, meter={base}", flush=True)
