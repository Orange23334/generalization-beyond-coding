#!/usr/bin/env python3
"""Sanity check for a RARG BRIGHT FAISS index. An index of zero vectors builds, searches and
scores without complaint, so this runs before an index is used.

    <clone>/.venv/bin/python bright_index_sanity.py --index-dir DIR --corpus-dir DIR --expected-docs N

Checks, all must pass (exit 0; otherwise exit 1):
  - ntotal == len(paths.json) == --expected-docs, no duplicate paths
  - paths.json == the corpus files with meta's extensions (same set)
  - meta: llama_nv_embed_reasoning_3b, avg pooling, query/passage prefixes, max_model_len 8192, dim 3072
  - 503 vectors sampled with a fixed seed: L2 norm min and max are 1.0000 to 4 decimals
  - full scan of every stored vector: zero all-zero rows, zero rows containing NaN or inf
"""
import argparse, json, os, sys
from pathlib import Path

import faiss
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True, type=Path)
    ap.add_argument("--corpus-dir", required=True, type=Path)
    ap.add_argument("--expected-docs", required=True, type=int)
    ap.add_argument("--sample", type=int, default=503)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    idx = faiss.read_index(str(a.index_dir / "index.faiss"))
    paths = json.load(open(a.index_dir / "paths.json", encoding="utf-8"))
    meta = json.load(open(a.index_dir / "meta.json", encoding="utf-8"))
    exts = tuple(meta.get("file_extensions") or [".txt", ".html", ".md"])
    corpus = set()
    for root, _dirs, files in os.walk(a.corpus_dir):
        for f in files:
            if f.endswith(exts):
                corpus.add(str(Path(root, f).relative_to(a.corpus_dir)))

    r = {"index_dir": str(a.index_dir), "ntotal": idx.ntotal, "dim": idx.d, "index_type": type(idx).__name__,
         "n_paths": len(paths), "n_unique_paths": len(set(paths)), "expected_docs": a.expected_docs,
         "n_corpus_files": len(corpus), "paths_equal_corpus": set(paths) == corpus,
         "meta": {k: meta.get(k) for k in ("model", "embed_model_type", "backend", "pooling", "query_prefix",
                                            "passage_prefix", "max_model_len", "embedding_dim", "num_documents")}}

    rng = np.random.default_rng(a.seed)
    ids = np.sort(rng.choice(idx.ntotal, size=min(a.sample, idx.ntotal), replace=False))
    vec = np.vstack([idx.reconstruct(int(i)) for i in ids]).astype(np.float64)
    norms = np.linalg.norm(vec, axis=1)
    r["sample"] = {"n": int(len(ids)), "seed": a.seed, "l2_min": f"{norms.min():.4f}", "l2_max": f"{norms.max():.4f}",
                   "zero_norm_rows": int((norms == 0).sum()), "nan_rows": int(np.isnan(vec).any(axis=1).sum())}

    zero = nonfinite = 0
    step = 8192
    for s in range(0, idx.ntotal, step):
        n = min(step, idx.ntotal - s)
        chunk = idx.reconstruct_n(s, n)
        nonfinite += int((~np.isfinite(chunk)).any(axis=1).sum())
        zero += int((np.abs(chunk).sum(axis=1) == 0).sum())
    r["full_scan"] = {"rows": idx.ntotal, "all_zero_rows": zero, "nonfinite_rows": nonfinite}

    checks = {
        "ntotal_eq_paths_eq_expected": idx.ntotal == len(paths) == a.expected_docs,
        "no_duplicate_paths": len(set(paths)) == len(paths),
        "paths_eq_corpus_files": r["paths_equal_corpus"],
        "meta_model_type": meta.get("embed_model_type") == "llama_nv_embed_reasoning_3b"
                           and "llama-nv-embed-reasoning-3b" in str(meta.get("model")),
        "meta_encoding": meta.get("pooling") == "avg" and meta.get("query_prefix") == "query: "
                         and meta.get("passage_prefix") == "passage: " and int(meta.get("max_model_len") or 0) == 8192,
        "dim_3072": idx.d == 3072 and int(meta.get("embedding_dim") or 0) == 3072,
        "sample_l2_is_1.0000": r["sample"]["l2_min"] == "1.0000" and r["sample"]["l2_max"] == "1.0000",
        "sample_no_zero_no_nan": r["sample"]["zero_norm_rows"] == 0 and r["sample"]["nan_rows"] == 0,
        "full_scan_no_zero_no_nonfinite": zero == 0 and nonfinite == 0,
    }
    r["checks"] = checks
    r["pass"] = all(checks.values())
    print(json.dumps(r, indent=1))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
