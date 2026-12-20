"""Row loader and corpus builder for STaRK-PRIME.

WHAT THIS PROVIDES
------------------
STaRK is three datasets (AMAZON, MAG, PRIME) scored separately; there is no official
cross-dataset score. This benchmark folder covers PRIME: the full official synthetic test split
of 2801 queries, retrieved over the whole 129,375-node candidate pool. AMAZON and MAG are not
materialized: their knowledge bases are 3.52 GB and 484 MB + 275 MB of archives against PRIME's
28 MB, and every task carries its own copy of the knowledge base.

RETRIEVAL IS OVER THE FULL POOL, NOT A SHORTLIST
------------------------------------------------
Every instance is handed the same complete PRIME knowledge base and must return node ids drawn
from range(129375), the candidate pool the official leaderboard scores against
(snap-stanford/stark-leaderboard @ a4853d13040afec21215dfa629a7683825c46041, app.py lines
181-185: `"prime": [i for i in range(129375)]`). Staging a shortlist of candidates that is
guaranteed to contain the gold answer would be a much easier task (reranking), and no published
STaRK score could be compared with it.

SOURCES, ALL PINNED, ALL FETCHED WHEN INSTANCES ARE MATERIALIZED
----------------------------------------------------------------
Hugging Face dataset snap-stanford/stark @ 88269e23e90587f99476c5dd74e235a0877e69be
  qa/prime/stark_qa/stark_qa.csv          11,204 rows: id, query, answer_ids
  qa/prime/split/test.index               the 2801 official synthetic test query ids
  skb/prime/processed.zip                 the knowledge base (28 MB)
Nothing is fetched when an instance module is imported: the agent's container has no network
access to these sources, and neither does the verifier. Every download happens while instances
are materialized, into `$COMPARE_WORK/datasets/stark/`.

WHY THE .pt FILES ARE READ WITHOUT torch
----------------------------------------
processed.zip stores edge_index and edge_types as torch pickles. Reading two integer arrays does
not justify a torch installation in the environment that materializes instances, so `_load_pt`
below reads the torch zip container directly with the standard pickle module and numpy, which is
enough for LongStorage arrays. torch is required in the verifier image, where the official grader
runs; that is declared through the imports of evaluator.py.

THE STAGED CORPUS IS THE BENCHMARK'S OWN CORPUS
-----------------------------------------------
`nodes.jsonl.xz` carries, for each of the 129,375 nodes, the document string that
`stark_qa.skb.prime.PrimeSKB.get_doc_info(idx)` produces -- the text the benchmark's own BM25
baseline indexes (`stark_qa/models/bm25.py`: `self.corpus = [skb.get_doc_info(idx) for idx in
skb.candidate_ids]`). `_doc_info` below reproduces that method's branches, including the
`clean_dict` pass PrimeSKB applies to node_info in its constructor.
`edges.csv.xz` carries the relational half of the semi-structured base: the 4,050,249 distinct
typed undirected edges behind PrimeKG's 8,100,498 directed rows, with the `display_relation`
names from edge_type_dict.

THIRD-PARTY ORIGIN
------------------
`_doc_info`, `_clean_dict` and `_GENE_PROTEIN_TEXT_EXPLAIN` re-express code of STaRK (stark-qa),
https://github.com/snap-stanford/stark at commit b246b9490b1dc216892ce78303140014506932c1:
stark_qa/skb/prime.py::get_doc_info and stark_qa/tools/process_text.py::clean_dict. License: MIT.
Modified: adapted to work on the raw node_info dictionaries without the stark_qa package.
"""
from __future__ import annotations

import io
import json
import lzma
import os
import pickle
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from compare.paths import DATASETS

# ---------------------------------------------------------------------------------------------
# Pinned sources.
# ---------------------------------------------------------------------------------------------
HF_REPO = "snap-stanford/stark"
HF_REVISION = "88269e23e90587f99476c5dd74e235a0877e69be"   # lastModified 2024-10-20T17:06:53Z
STARK_REPO = "https://github.com/snap-stanford/stark"
STARK_COMMIT = "b246b9490b1dc216892ce78303140014506932c1"  # ships stark_qa/evaluator.py
LEADERBOARD_SPACE = "snap-stanford/stark-leaderboard"
LEADERBOARD_SHA = "a4853d13040afec21215dfa629a7683825c46041"

DEFAULT_DATASET = "prime"
DEFAULT_SPLIT = "test"

# The retrieval denominator, verbatim from the official leaderboard's own configuration
# (app.py lines 181-185). PRIME's range covers every node because PrimeSKB sets
# `candidate_types = NODE_TYPES`, i.e. all ten types qualify as answers.
CANDIDATE_RANGES = {
    "amazon": (0, 957192),
    "mag": (1172724, 1872968),
    "prime": (0, 129375),
}

# Only PRIME is materialized. The other two are named so that their absence is visible and their
# pool ranges and split sizes are on record.
SHIPPED_DATASETS = ("prime",)

# Official split sizes, counted from the pinned release (not from the paper's ratios).
SPLIT_SIZES = {
    "amazon": {"train": 5910, "val": 1548, "test": 1642, "test-0.1": 164},
    "mag": {"train": 7993, "val": 2665, "test": 2665, "test-0.1": 266},
    "prime": {"train": 6162, "val": 2241, "test": 2801, "test-0.1": 280},
}

TOP_K = 100   # the leaderboard scores only the first 100 submitted ids; see evaluator.py

_HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"

_PRIME_NODE_TYPES = [
    "disease", "gene/protein", "molecular_function", "drug", "pathway",
    "anatomy", "effect/phenotype", "biological_process", "cellular_component", "exposure",
]
# stark_qa/skb/prime.py::get_doc_info, verbatim key -> gloss map.
_GENE_PROTEIN_TEXT_EXPLAIN = {
    "name": "gene name",
    "type_of_gene": "gene types",
    "alias": "other gene names",
    "other_names": "extended other gene names",
    "genomic_pos": "genomic position",
    "generif": "PubMed text",
    "interpro": "protein family and classification information",
    "summary": "protein summary text",
}

_QA_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------
# Fetching. Only while instances are materialized.
# ---------------------------------------------------------------------------------------------
def _cache_dir() -> Path:
    return DATASETS / "stark"


def _fetch(rel_path: str) -> Path:
    """Download one pinned file from the Hugging Face revision into the dataset cache."""
    dest = _cache_dir() / rel_path.replace("/", "__")
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{_HF_BASE}/{rel_path}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=1800) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


# ---------------------------------------------------------------------------------------------
# A torch-pickle reader that needs only numpy.
# ---------------------------------------------------------------------------------------------
_PT_DTYPES = {
    "DoubleStorage": "float64", "FloatStorage": "float32", "HalfStorage": "float16",
    "LongStorage": "int64", "IntStorage": "int32", "ShortStorage": "int16",
    "CharStorage": "int8", "ByteStorage": "uint8", "BoolStorage": "bool",
    "double": "float64", "float": "float32", "half": "float16", "long": "int64",
    "int": "int32", "short": "int16", "char": "int8", "byte": "uint8", "bool": "bool",
}


class _StorageType:
    def __init__(self, name: str) -> None:
        self.name = name


def _load_pt(blob: bytes):
    """Read a `torch.save`d tensor out of its zip container using numpy only."""
    import numpy as np

    zf = zipfile.ZipFile(io.BytesIO(blob))
    pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
    prefix = pkl_name[: -len("data.pkl")]

    def _rebuild(storage, offset, size, stride, *_rest):
        dtype, key = storage
        arr = np.frombuffer(zf.read(f"{prefix}data/{key}"), dtype=dtype)
        view = np.lib.stride_tricks.as_strided(
            arr[offset:], shape=tuple(size),
            strides=tuple(s * arr.dtype.itemsize for s in stride))
        return view.copy()

    class _U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild
            if module == "torch" and name.endswith("Storage"):
                return _StorageType(name)
            if module == "torch.serialization" and name == "_get_layout":
                return lambda x: x
            return super().find_class(module, name)

        def persistent_load(self, pid):
            tag, stype, key = pid[0], pid[1], pid[2]
            if tag != "storage":
                raise pickle.UnpicklingError(f"unsupported persistent id {tag!r}")
            name = stype.name if isinstance(stype, _StorageType) else str(stype)
            return (_PT_DTYPES[name.split(".")[-1]], key)

    return _U(io.BytesIO(zf.read(pkl_name))).load()


# ---------------------------------------------------------------------------------------------
# The corpus: exactly what stark_qa's own baselines index.
# ---------------------------------------------------------------------------------------------
def _clean_dict(dictionary: dict, remove_values=("", "nan")) -> dict:
    """stark_qa/tools/process_text.py::clean_dict. PrimeSKB applies it to node_info in __init__,
    so get_doc_info never sees the dropped keys, and this function must not either."""
    out = {}
    for k, v in dictionary.items():
        if isinstance(v, dict):
            out[k] = _clean_dict(v, remove_values)
        elif str(v) in remove_values:
            pass
        else:
            out[k] = v
    return out


def _doc_info(info: dict) -> str:
    """stark_qa/skb/prime.py::get_doc_info(idx, add_rel=False, compact=False)."""
    doc = f"- name: {info.get('name')}\n"
    doc += f"- type: {info.get('type')}\n"
    doc += f"- source: {info.get('source')}\n"

    feature_text = "- details:\n"
    feature_cnt = 0
    node_type = info.get("type")
    for key, value in (info.get("details") or {}).items():
        if str(value) in ["", "nan"] or key.startswith("_") or "_id" in key:
            continue
        if node_type == "gene/protein" and key in _GENE_PROTEIN_TEXT_EXPLAIN:
            if "interpro" in key:
                if isinstance(value, dict):
                    value = [value]
                value = [v["desc"] for v in value]
            if "generif" in key:
                value = "; ".join([v["text"] for v in value])
                value = " ".join(value.split(" ")[:50000])
            if "genomic_pos" in key and isinstance(value, list):
                value = value[0]
            feature_text += f"  - {key} ({_GENE_PROTEIN_TEXT_EXPLAIN[key]}): {value}\n"
        else:
            feature_text += f"  - {key}: {value}\n"
        feature_cnt += 1
    if feature_cnt == 0:
        feature_text = ""
    return doc + feature_text


def corpus_dir(dataset: str = DEFAULT_DATASET) -> Path:
    return _cache_dir() / "corpus" / dataset


CORPUS_FILES = ("nodes.jsonl.xz", "edges.csv.xz")


def build_corpus(dataset: str = DEFAULT_DATASET) -> Path:
    """Materialize the shared knowledge base once. Returns the directory holding it.

    Two files, xz-compressed because every emitted task carries its own copy:
      nodes.jsonl.xz  129,375 lines, {"id", "type", "name", "source", "doc"}
      edges.csv.xz    src,dst,relation over the distinct typed undirected edges
    """
    if dataset != "prime":
        raise NotImplementedError(
            f"only {SHIPPED_DATASETS} are materialized by this build; {dataset!r} would need its "
            f"own knowledge base staged and is out of the container budget (see the module "
            f"docstring)")
    import numpy as np

    out = corpus_dir(dataset)
    done = out / ".complete"
    if done.is_file() and all((out / f).is_file() for f in CORPUS_FILES):
        return out
    out.mkdir(parents=True, exist_ok=True)

    zf = zipfile.ZipFile(_fetch(f"skb/{dataset}/processed.zip"))
    node_info = pickle.loads(zf.read("processed/node_info.pkl"))
    node_info = {k: _clean_dict(v) for k, v in node_info.items()}
    edge_type_dict = pickle.loads(zf.read("processed/edge_type_dict.pkl"))
    edge_index = _load_pt(zf.read("processed/edge_index.pt"))
    edge_types = _load_pt(zf.read("processed/edge_types.pt"))

    lo, hi = CANDIDATE_RANGES[dataset]
    if len(node_info) != hi - lo or min(node_info) != lo or max(node_info) != hi - 1:
        raise RuntimeError(
            f"{dataset}: node_info covers {min(node_info)}..{max(node_info)} "
            f"({len(node_info)} nodes) but the leaderboard's candidate pool is range({lo}, {hi}). "
            f"The candidate denominator and the staged corpus must be the same set.")

    tmp = out / "nodes.jsonl.xz.part"
    with lzma.open(tmp, "wt", encoding="utf-8", preset=6) as f:
        for idx in range(lo, hi):
            info = node_info[idx]
            f.write(json.dumps({"id": idx, "type": info.get("type"), "name": info.get("name"),
                                "source": info.get("source"), "doc": _doc_info(info)},
                               ensure_ascii=False) + "\n")
    os.replace(tmp, out / "nodes.jsonl.xz")

    # PrimeKG's kg.csv lists every edge in both directions, so the 8,100,498 rows collapse to
    # 4,050,249 distinct (min, max, relation) triples. Storing one direction halves the file and
    # loses nothing: the SKB itself is undirected (`SKB.__init__` calls `to_undirected`).
    src, dst = edge_index[0], edge_index[1]
    a = np.minimum(src, dst).astype(np.int64)
    b = np.maximum(src, dst).astype(np.int64)
    span = int(hi) + 1
    key = a * span + b + edge_types.astype(np.int64) * span * span
    _, first = np.unique(key, return_index=True)
    first.sort()
    rel_names = [edge_type_dict[i] for i in range(len(edge_type_dict))]
    tmp = out / "edges.csv.xz.part"
    with lzma.open(tmp, "wt", encoding="utf-8", preset=6) as f:
        f.write("src,dst,relation\n")
        for j in first:
            f.write(f"{int(a[j])},{int(b[j])},{rel_names[int(edge_types[j])]}\n")
    os.replace(tmp, out / "edges.csv.xz")

    done.write_text(json.dumps({
        "dataset": dataset,
        "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
        "n_nodes": hi - lo, "candidate_range": [lo, hi],
        "n_directed_edges": int(edge_index.shape[1]), "n_unique_typed_edges": int(len(first)),
        "node_doc_source": "stark_qa/skb/prime.py::get_doc_info(add_rel=False)",
    }, indent=1) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------------------
# QA rows.
# ---------------------------------------------------------------------------------------------
def _qa(dataset: str, split: str) -> dict[str, Any]:
    ck = f"{dataset}/{split}"
    if ck in _QA_CACHE:
        return _QA_CACHE[ck]

    import csv as _csv

    rows: dict[int, dict[str, Any]] = {}
    path = _fetch(f"qa/{dataset}/stark_qa/stark_qa.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            rows[int(row["id"])] = {
                "query": row["query"],
                "answer_ids": [int(x) for x in json.loads(row["answer_ids"])],
            }
    total = sum(SPLIT_SIZES[dataset][s] for s in ("train", "val", "test"))
    if len(rows) != total:
        raise RuntimeError(f"{dataset}: expected {total} QA rows at the pinned revision, "
                           f"got {len(rows)}")

    order = [int(x) for x in _fetch(f"qa/{dataset}/split/{split}.index").read_text().split()]
    expected = SPLIT_SIZES[dataset][split]
    if len(order) != expected:
        raise RuntimeError(f"{dataset}/{split}: expected {expected} query ids, got {len(order)}")
    missing = [q for q in order if q not in rows]
    if missing:
        raise RuntimeError(f"{dataset}/{split}: {len(missing)} split ids absent from the QA csv")

    out = {"order": order, "rows": rows}
    _QA_CACHE[ck] = out
    return out


def n_instances(split: str = DEFAULT_SPLIT, dataset: str = DEFAULT_DATASET) -> int:
    """How many instances this build materializes.

    Not read from the file: the count is the declared denominator, and a changed release must
    fail, which `_qa` makes it do.
    """
    return SPLIT_SIZES[dataset][split]


def load_instance(index: int, split: str = DEFAULT_SPLIT,
                  dataset: str = DEFAULT_DATASET) -> dict[str, Any]:
    n = n_instances(split, dataset)
    if not 0 <= index < n:
        raise IndexError(f"index {index} out of range; {dataset}/{split} holds {n} queries")
    qa = _qa(dataset, split)
    query_id = qa["order"][index]
    row = qa["rows"][query_id]
    lo, hi = CANDIDATE_RANGES[dataset]
    bad = [a for a in row["answer_ids"] if not lo <= a < hi]
    if bad:
        raise RuntimeError(f"{dataset}/{split} query {query_id}: gold ids {bad} fall outside the "
                           f"candidate pool range({lo}, {hi})")
    return {
        "global_index": index,
        "dataset": dataset,
        "split": split,
        "query_id": query_id,
        "question": row["query"],
        "instance_result": {
            "answer_ids": row["answer_ids"],
            "query_id": query_id,
            "dataset": dataset,
            # `domain` and `split` are the emitter's stratification keys. Every instance here
            # carries domain="prime". If a second dataset were materialized into the same root,
            # the emitter would refuse a prefix that leaves one of them out.
            "domain": dataset,
            "split": split,
            "candidate_range": [lo, hi],
            "n_candidates": hi - lo,
            "top_k": TOP_K,
            "upstream": {
                "hf_repo": HF_REPO,
                "hf_revision": HF_REVISION,
                "qa_file": f"qa/{dataset}/stark_qa/stark_qa.csv",
                "split_file": f"qa/{dataset}/split/{split}.index",
                "skb_file": f"skb/{dataset}/processed.zip",
                "grader": f"{STARK_REPO} @{STARK_COMMIT} stark_qa/evaluator.py",
                "candidate_pool_source": (f"hf-space {LEADERBOARD_SPACE} @{LEADERBOARD_SHA} "
                                          f"app.py lines 181-185"),
            },
        },
    }
