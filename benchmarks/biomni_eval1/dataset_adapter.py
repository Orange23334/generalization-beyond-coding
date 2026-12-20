"""Load Biomni-Eval1: 433 biomedical reasoning instances across 10 tasks.

The official scorer reads the dataset at scoring time; this adapter does not. Upstream's
BiomniEval1.__init__ runs `pd.read_parquet("hf://datasets/biomni/Eval1/biomni_eval1_dataset.parquet")`,
an unpinned network read inside the grading process. A task container without network cannot do
that, and an unpinned dataset makes a score irreproducible. The scorer file is still shipped
unchanged (`_official_biomni_eval.py`), because `_compute_reward` is the part that matters and it
is a pure function; the evaluator constructs the class without running __init__ and passes the
gold answer in from instance_result. The scoring logic is upstream's; only the data path differs.

The dataset file is downloaded at a pinned revision, checked against a SHA-256 digest and cached
under `compare.paths.DATASETS / "biomni_eval1"` (or under `BIOMNI_EVAL1_CACHE` when it is set).
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Any

HF_REPO = "biomni/Eval1"
HF_REVISION = "51f97feb9e377fac7384faae49046bc067283c38"
GH_REPO = "snap-stanford/Biomni"
GH_COMMIT = "400c1f366b96a35ca253e13c9b06c5076af41d65"

HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"
SOURCE_URL = f"https://huggingface.co/datasets/{HF_REPO}/tree/{HF_REVISION}"
SCORER_SOURCE = (
    f"{GH_REPO} @{GH_COMMIT} biomni/eval/biomni_eval1.py::BiomniEval1._compute_reward, "
    "vendored verbatim as _official_biomni_eval.py"
)

PARQUET = "biomni_eval1_dataset.parquet"
PARQUET_SHA256 = "cb8443b059cfc81d3d94bab35473bb271b4e7e1935473f2b61b5fae58a2db861"
# Digest of `_official_biomni_eval.py` as shipped in this folder: the upstream file preceded by the
# origin header. The upstream file alone has the digest 440dae78...69f8 given in that header.
SCORER_SHA256 = "ba7a70a03cd28a877242babb1d7a0a74dbde315ffc85abe2b70099b60f4e575b"

DEFAULT_SPLIT = "val"
N_INSTANCES = 433
TASKS = ("crispr_delivery", "gwas_causal_gene_gwas_catalog", "gwas_causal_gene_opentargets",
         "gwas_causal_gene_pharmaprojects", "gwas_variant_prioritization", "lab_bench_dbqa",
         "lab_bench_seqqa", "patient_gene_detection", "rare_disease_diagnosis",
         "screen_gene_retrieval")

_ROWS: list[dict[str, Any]] | None = None


def _cache_dir() -> Path:
    """The dataset cache of this benchmark; `BIOMNI_EVAL1_CACHE` overrides it for a shared cache."""
    override = os.environ.get("BIOMNI_EVAL1_CACHE")
    if override:
        return Path(override)
    from compare.paths import DATASETS
    return DATASETS / "biomni_eval1"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.exists() and dest.stat().st_size > 0):
        urllib.request.urlretrieve(url, dest)
    return dest


def materialize_sources() -> dict[str, str]:
    cache = _cache_dir()
    pq = _fetch(f"{HF_BASE}/{PARQUET}", cache / "eval1.parquet")
    got = _sha256(pq)
    if got != PARQUET_SHA256:
        raise RuntimeError(f"{PARQUET} digest changed: expected {PARQUET_SHA256}, got {got}")
    scorer = Path(__file__).with_name("_official_biomni_eval.py")
    got_sc = _sha256(scorer)
    if got_sc != SCORER_SHA256:
        raise RuntimeError(
            f"_official_biomni_eval.py digest changed: expected {SCORER_SHA256}, got {got_sc}")
    return {PARQUET: PARQUET_SHA256, "_official_biomni_eval.py": SCORER_SHA256,
            "hf_revision": HF_REVISION, "github_commit": GH_COMMIT}


def rows() -> list[dict[str, Any]]:
    """Every instance, ordered by (task_name, task_instance_id).

    The parquet's own order interleaves tasks unevenly, and a prefix of it is not a sample of the
    benchmark: sorting by task makes the task structure explicit and `stratification` records it.
    """
    global _ROWS
    if _ROWS is None:
        import pandas as pd
        path = _cache_dir() / "eval1.parquet"
        if not path.exists():
            materialize_sources()
        df = pd.read_parquet(path).sort_values(["task_name", "task_instance_id"]).reset_index(drop=True)
        _ROWS = df.to_dict("records")
    return _ROWS


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    del split
    return len(rows())


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    del split
    all_rows = rows()
    if not 0 <= index < len(all_rows):
        raise IndexError(f"instance {index} out of range (have {len(all_rows)})")
    r = all_rows[index]
    return {
        "prompt": str(r["prompt"]),
        "instance_result": {
            "task_name": str(r["task_name"]),
            "task_instance_id": int(r["task_instance_id"]),
            "biomni_instance_id": str(r["instance_id"]),
            "answer": str(r["answer"]),
            "split": str(r["split"]),
            "instance_index": index,
        },
    }
