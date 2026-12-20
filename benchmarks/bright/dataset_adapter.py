"""Row loader for BRIGHT, restricted to the four domains the paired SOTA agent evaluates.

BRIGHT (xlangai/BRIGHT, revision 3066d29c9651a576c8aba4832d249807b181ecae) publishes twelve
domains. The SOTA agent, RARG (arXiv:2607.24223, "A New Role for Relevance: Guiding Corpus
Interaction in Agentic Search", code LeqsNaN/RARG), states: "we follow DCI and use four BRIGHT
subsets: biology, earth science, economics, and robotics. ... The four subsets contain
103/116/103/101 questions over corpora of 57K/121K/50K/62K documents, and we report nDCG@10."

Those counts match the release exactly -- 103/116/103/101 queries and
57,359/121,249/50,220/61,961 documents -- so the evaluation set is fully reconstructible. The
remaining eight BRIGHT domains are omitted rather than folded in, because the published average
is over these four.

Instances run in domain order:
    biology        0- 102   (103)
    earth_science  103-218   (116)
    economics      219-321   (103)
    robotics       322-422   (101)

The corpus is per-domain and shared by every query in that domain, so it is written once per
domain by the generator and linked into each instance rather than copied 423 times.
"""
from __future__ import annotations
import json, urllib.request
from pathlib import Path
from typing import Any

HF_DATASET = "xlangai/BRIGHT"
SOURCE_REVISION = "3066d29c9651a576c8aba4832d249807b181ecae"
COMPARATOR_REPO = "LeqsNaN/RARG"
DOMAINS = ("biology", "earth_science", "economics", "robotics")
EXPECTED_QUERIES = {"biology": 103, "earth_science": 116, "economics": 103, "robotics": 101}
EXPECTED_DOCS = {"biology": 57359, "earth_science": 121249, "economics": 50220, "robotics": 61961}
TOP_K = 10
DEFAULT_SPLIT = "test"
_EX: dict[str, list[dict[str, Any]]] = {}
_INDEX: list[tuple[str, int]] | None = None


def _cache_dir() -> Path:
    # Imported here so that the module itself loads where the `compare` package is not installed.
    from compare.paths import DATASETS
    return DATASETS / "bright"


def corpus_path(domain: str) -> Path:
    return _cache_dir() / f"corpus_{domain}.jsonl"


def _hf_url(kind: str, domain: str) -> str:
    return (f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{SOURCE_REVISION}"
            f"/{kind}/{domain}-00000-of-00001.parquet")


def _ensure(kind: str, domain: str) -> Path:
    """Fetch one parquet from the pinned revision if it is not cached yet.

    Everything here comes from the public dataset at a pinned revision, so no separate hosting
    is needed to reproduce the build.
    """
    p = _cache_dir() / f"{kind}_{domain}.parquet"
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        with urllib.request.urlopen(_hf_url(kind, domain), timeout=1800) as r:
            tmp.write_bytes(r.read())
        tmp.replace(p)
    return p


def _examples(domain: str) -> list[dict[str, Any]]:
    if domain not in _EX:
        p = _ensure("examples", domain)
        import pyarrow.parquet as pq
        rows = pq.read_table(p).to_pylist()
        if len(rows) != EXPECTED_QUERIES[domain]:
            raise RuntimeError(f"{domain}: expected {EXPECTED_QUERIES[domain]} queries, got {len(rows)}")
        _EX[domain] = rows
    return _EX[domain]


def _index() -> list[tuple[str, int]]:
    global _INDEX
    if _INDEX is None:
        _INDEX = [(d, i) for d in DOMAINS for i in range(len(_examples(d)))]
    return _INDEX


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return len(_index())


def _ensure_corpus(domain: str) -> Path:
    """Build corpus_<domain>.jsonl from the published documents parquet if absent."""
    p = corpus_path(domain)
    if not p.is_file():
        import pyarrow.parquet as pq
        rows = pq.read_table(_ensure("documents", domain)).to_pylist()
        if len(rows) != EXPECTED_DOCS[domain]:
            raise RuntimeError(f"{domain}: expected {EXPECTED_DOCS[domain]} documents, got {len(rows)}")
        tmp = p.with_suffix(".part")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "content": r["content"]}, ensure_ascii=False) + "\n")
        tmp.replace(p)
    return p


def corpus_doc_count(domain: str) -> int:
    p = _ensure_corpus(domain)
    with p.open("rb") as f:
        return sum(1 for _ in f)


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    idx = _index()
    if not 0 <= index < len(idx):
        raise IndexError(f"index {index} out of range; this build holds {len(idx)} queries")
    domain, row_i = idx[index]
    row = _examples(domain)[row_i]
    gold = [str(g) for g in (row["gold_ids"] or [])]
    # 'N/A' is BRIGHT's filler for "nothing excluded"; it is not a document id.
    excluded = [str(x) for x in (row["excluded_ids"] or []) if str(x) != "N/A"]
    if set(gold) & set(excluded):
        raise RuntimeError(f"{domain}#{row_i}: gold and excluded ids overlap, which BRIGHT asserts cannot happen")
    if not gold:
        raise RuntimeError(f"{domain}#{row_i}: no gold ids")
    return {
        "global_index": index,
        "split": split,
        "domain": domain,
        "query": row["query"],
        "corpus_file": str(_ensure_corpus(domain)),
        "n_docs": EXPECTED_DOCS[domain],
        "instance_result": {
            "query_id": str(row["id"]),
            "domain": domain,
            "gold_ids": gold,
            "excluded_ids": excluded,
            "n_gold": len(gold),
            "n_docs": EXPECTED_DOCS[domain],
            "top_k": TOP_K,
            "upstream": {"hf_dataset": HF_DATASET, "revision": SOURCE_REVISION,
                         "domain": domain, "row_index": row_i},
        },
    }
